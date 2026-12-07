import copy
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gnss_joint_constraints as joint
from gnss_datum import datum_metadata, enu_to_lla, lla_to_enu
from gnss_georeference import antenna_map_point, fit_georeference, geo_to_map, transform_points


class GNSSJointConstraintsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.origin = np.array([30.40778372175, 114.26079750533333, 16.652899999171495])
        cls.lever = np.array([-2.046, -.365, .03])
        cls.G = np.eye(4)
        cls.G[:3, :3] = Rotation.from_euler('xyz', [.4, -.7, -85.], degrees=True).as_matrix()
        cls.G[:3, 3] = [25., -210., .8]
        metadata = datum_metadata('CGCS2000', 2000., {'service': 'synthetic CGCS2000 test'})
        cls.base_poses, stations = {}, []
        for i, theta in enumerate(np.linspace(0., 2. * np.pi, 20, endpoint=False)):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler('xyz', [.02*np.cos(theta), .01*np.sin(theta), theta]).as_matrix()
            pose[:3, 3] = [80*np.cos(theta), 55*np.sin(theta), 2*np.sin(2*theta)]
            key = ('run06_rtk', 'S%04d' % i)
            cls.base_poses[key] = pose
            position = transform_points(antenna_map_point(pose, cls.lever), cls.G)
            lla = enu_to_lla(position, cls.origin, 'CGCS2000')
            stations.append(dict(session=key[0], station_id=key[1], eligible=True, reasons=[],
                datum='CGCS2000', datum_reference_epoch=2000., datum_confirmed=True,
                latitude_deg=float(lla[0]), longitude_deg=float(lla[1]), ellipsoid_height_m=float(lla[2])))
        # Real input artifacts also contain stations with no usable GNSS.
        cls.base_poses[('run01', 'S0000')] = np.eye(4)
        stations.append(dict(session='run01', station_id='S0000', eligible=False,
            reasons=['no_gnss_topics'], datum='CGCS2000', datum_reference_epoch=2000.,
            datum_confirmed=True, latitude_deg=None, longitude_deg=None, ellipsoid_height_m=None))
        cls.base_anchors = dict(schema_version=1, status='complete', datum_confirmed=True,
            height_reference='ellipsoidal', stations=stations,
            lever_arm_lidar_m=[-2.1, -.32, -.2], **metadata)
        cls.check_keys = [('run06_rtk', 'S%04d' % i) for i in (2, 7, 11, 16)]
        cls.base_reference = fit_georeference(cls.base_poses, stations,
            lever_arm_lidar_m=cls.lever, lever_arm_confirmed=True,
            lever_arm_source='synthetic_measured_lidar_to_antenna', lever_arm_uncertainty_m=.005,
            datum='CGCS2000', datum_confirmed=True, datum_reference_epoch=2000.,
            datum_source=metadata['datum_source'], origin_lla=cls.origin,
            held_out_keys=cls.check_keys, maximum_horizontal_rmse_m=.30)
        if not cls.base_reference['accepted']:
            raise AssertionError(cls.base_reference['failures'])
        cls.base_context = joint.prepare_joint_context(cls.base_poses, cls.base_anchors,
            cls.base_reference, lever_arm_lidar_m=cls.lever)

    def setUp(self):
        self.poses = {key: value.copy() for key, value in self.base_poses.items()}
        self.anchors = copy.deepcopy(self.base_anchors)
        self.reference = copy.deepcopy(self.base_reference)
        self.context = copy.deepcopy(self.base_context)

    def prepare(self, **kwargs):
        return joint.prepare_joint_context(self.poses, self.anchors, self.reference,
                                          lever_arm_lidar_m=self.lever, **kwargs)

    def move_anchor(self, row, shift):
        lla = [row['latitude_deg'], row['longitude_deg'], row['ellipsoid_height_m']]
        position = lla_to_enu(lla, self.origin, 'CGCS2000')
        moved = enu_to_lla(position + np.asarray(shift), self.origin, 'CGCS2000')
        row.update(latitude_deg=float(moved[0]), longitude_deg=float(moved[1]),
                   ellipsoid_height_m=float(moved[2]))

    def test_cgcs_fixed_origin_full_lever_and_exact_node_order(self):
        context = self.context
        self.assertEqual(context['node_order'], [list(key) for key in self.poses])
        self.assertEqual(context['origin_lla'], self.origin.tolist())
        self.assertEqual(context['datum'], 'CGCS2000')
        self.assertEqual(context['datum_reference_epoch'], 2000.)
        self.assertEqual(context['height_reference'], 'ellipsoidal')
        self.assertEqual(context['lever_arm_lidar_m'], self.lever.tolist())
        self.assertEqual(context['fit_station_keys'], self.reference['fit_station_keys'])
        self.assertEqual(context['check_station_keys'], self.reference['check_station_keys'])
        self.assertEqual(context['limits'], self.reference['limits'])
        self.assertEqual(len(context['factors']), 16)
        self.assertEqual(len(context['check_observations']), 4)
        self.assertEqual(context['fit_outlier_fraction'], 0.)
        for factor in context['factors']:
            key = tuple(factor['station_key'])
            self.assertEqual(list(self.poses)[factor['node']], key)
            self.assertNotIn(key, self.check_keys)
            expected = transform_points(antenna_map_point(self.poses[key], self.lever), self.G)
            np.testing.assert_allclose(factor['position_enu_m'], expected, atol=2e-8)
            np.testing.assert_allclose(factor['covariance_enu_m2'], np.diag([.05**2, .05**2, .15**2]))
        np.testing.assert_allclose(context['initial_T_enu_from_map'], self.G, atol=2e-8)
        json.dumps(context, allow_nan=False)

    def test_check_perturbations_cannot_change_initialization_factors_or_weights(self):
        for row in self.anchors['stations']:
            if (row['session'], row['station_id']) in self.check_keys:
                self.move_anchor(row, [100., -80., 20.])
                row['covariance_enu_m2'] = np.diag([4., 9., 16.]).tolist()
        changed = self.prepare()
        for key in ('initial_T_enu_from_map', 'factors', 'fit_inlier_station_keys',
                    'fit_outlier_station_keys', 'origin_lla', 'limits', 'noise_floor_m',
                    'optimization_inputs_sha256', 'initialization'):
            self.assertEqual(changed[key], self.context[key], key)
        good = joint.evaluate_joint_solution(self.poses, self.G, self.context)
        bad = joint.evaluate_joint_solution(self.poses, self.G, changed)
        self.assertTrue(good['accepted'])
        self.assertFalse(bad['accepted'])
        self.assertEqual(good['fit_statistics'], bad['fit_statistics'])
        self.assertEqual(bad['check_statistics']['count'], 4)
        self.assertGreater(bad['check_statistics']['horizontal_rmse_m'], 100.)
        self.assertFalse(bad['check_outlier_removal'])

    def test_reference_transform_is_not_an_initialization_shortcut(self):
        unrelated = np.asarray(self.reference['T_enu_from_map'])
        unrelated[:3, 3] += [300., -200., 50.]
        self.reference['T_enu_from_map'] = unrelated.tolist()
        self.reference['T_map_from_enu'] = np.linalg.inv(unrelated).tolist()
        changed = self.prepare()
        self.assertEqual(changed['initial_T_enu_from_map'], self.context['initial_T_enu_from_map'])
        self.assertFalse(changed['initialization']['reference_transform_used'])

    def test_fixed_G_evaluation_does_not_align_away_translation_error(self):
        wrong = self.G.copy()
        wrong[:3, 3] += [2., 0., 0.]
        with (mock.patch.object(joint, '_robust_rigid', side_effect=AssertionError('unexpected refit')),
              mock.patch.object(joint, '_refine_covariances', side_effect=AssertionError('unexpected refit'))):
            result = joint.evaluate_joint_solution(self.poses, wrong, self.context)
        self.assertFalse(result['accepted'])
        self.assertAlmostEqual(result['check_statistics']['horizontal_rmse_m'], 2., places=7)
        self.assertEqual(result['T_enu_from_map'], wrong.tolist())
        self.assertFalse(result['transform_refitted_for_evaluation'])
        self.assertEqual(result['check_station_keys'], self.reference['check_station_keys'])

    def test_exported_ENU_poses_with_identity_G_have_same_physical_residuals(self):
        local = joint.evaluate_joint_solution(self.poses, self.G, self.context)
        enu_poses = {key: self.G @ pose for key, pose in self.poses.items()}
        enu = joint.evaluate_joint_solution(enu_poses, np.eye(4), self.context, map_frame='map')
        self.assertTrue(enu['accepted'], enu['failures'])
        self.assertEqual(enu['T_enu_from_map'], np.eye(4).tolist())
        self.assertEqual(enu['T_map_from_enu'], np.eye(4).tolist())
        self.assertTrue(enu['map_geometry_changed'])
        self.assertTrue(enu['gnss_used_for_registration'])
        for a, b in zip(local['station_residuals'], enu['station_residuals']):
            np.testing.assert_allclose(a['residual_enu_m'], b['residual_enu_m'], atol=1e-12, rtol=0.)
        first = self.context['check_observations'][0]
        np.testing.assert_allclose(geo_to_map(first['lla'], enu), first['position_enu_m'], atol=1e-9)
        json.dumps(enu, allow_nan=False)

    def test_fit_only_outlier_selection_stays_frozen_and_all_fit_statistics_remain_visible(self):
        row = self.anchors['stations'][0]
        self.assertNotIn((row['session'], row['station_id']), self.check_keys)
        self.move_anchor(row, [25., -30., 4.])
        context = self.prepare()
        self.assertEqual(context['fit_outlier_station_keys'], ['run06_rtk/S0000'])
        self.assertEqual(len(context['factors']), 15)
        result = joint.evaluate_joint_solution(self.poses, self.G, context)
        self.assertTrue(result['accepted'], result['failures'])
        self.assertEqual(result['fit_statistics']['count'], 15)
        self.assertEqual(result['fit_all_statistics']['count'], 16)
        self.assertGreater(result['fit_all_statistics']['horizontal_rmse_m'], 5.)
        self.assertLess(result['fit_statistics']['horizontal_rmse_m'], 1e-7)
        self.assertEqual(result['fit_outlier_station_keys'], context['fit_outlier_station_keys'])

    def test_covariance_is_SPD_and_explicit_physical_noise_floors_are_applied(self):
        row = self.anchors['stations'][0]
        row['covariance_enu_m2'] = [[.0004, .0001, 0.], [.0001, .0009, 0.], [0., 0., .01]]
        context = self.prepare(horizontal_sigma_m=.06, vertical_sigma_m=.20)
        covariance = np.asarray(context['factors'][0]['covariance_enu_m2'])
        np.testing.assert_allclose(np.diag(covariance), [.06**2, .06**2, .20**2])
        self.assertEqual(covariance[0, 1], .0001)
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) > 0.))
        self.assertNotEqual(context['optimization_inputs_sha256'], self.context['optimization_inputs_sha256'])

    def test_invalid_covariances_and_sigmas_fail_closed(self):
        for value in ([[1., 0., 0.], [0., -1., 0.], [0., 0., 1.]],
                      [[1., .5, 0.], [0., 1., 0.], [0., 0., 1.]],
                      [[1., 0., 0.], [0., float('nan'), 0.], [0., 0., 1.]]):
            self.anchors = copy.deepcopy(self.base_anchors)
            self.anchors['stations'][0]['covariance_enu_m2'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'covariance'):
                self.prepare()
        self.anchors = copy.deepcopy(self.base_anchors)
        self.anchors['stations'][0]['horizontal_sigma_m'] = 0.
        with self.assertRaisesRegex(ValueError, 'horizontal_sigma'):
            self.prepare()
        self.anchors = copy.deepcopy(self.base_anchors)
        with self.assertRaisesRegex(ValueError, 'vertical_sigma'):
            self.prepare(vertical_sigma_m=float('inf'))

    def test_exact_station_sets_and_frozen_split_are_enforced(self):
        self.anchors['stations'].append(copy.deepcopy(self.anchors['stations'][0]))
        with self.assertRaisesRegex(ValueError, 'duplicate GNSS'):
            self.prepare()
        self.anchors = copy.deepcopy(self.base_anchors)
        self.anchors['stations'].pop()
        with self.assertRaisesRegex(ValueError, 'match the complete pose table'):
            self.prepare()
        self.anchors = copy.deepcopy(self.base_anchors)
        self.reference['check_station_keys'][0] = self.reference['fit_station_keys'][0]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.prepare()
        reordered = dict(reversed(list(self.poses.items())))
        with self.assertRaisesRegex(ValueError, 'identity/order'):
            joint.evaluate_joint_solution(reordered, self.G, self.context)

    def test_datum_height_lever_and_outlier_policy_cannot_be_silently_changed(self):
        for changes in ({'datum': 'WGS84'}, {'height_reference': 'orthometric'}):
            self.anchors = copy.deepcopy(self.base_anchors)
            self.anchors.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.prepare()
        self.anchors = copy.deepcopy(self.base_anchors)
        with self.assertRaisesRegex(ValueError, 'lever arm differs'):
            joint.prepare_joint_context(self.poses, self.anchors, self.reference,
                lever_arm_lidar_m=[0., 0., 0.])
        self.reference['maximum_fit_outlier_fraction'] = .3
        with self.assertRaisesRegex(ValueError, 'outlier allowance'):
            self.prepare()

    def test_context_cannot_insert_check_factors_or_discard_check_observations(self):
        row = self.context['check_observations'][0]
        self.context['factors'].append({k: row[k] for k in
            ('node', 'position_enu_m', 'covariance_enu_m2', 'station_key')})
        with self.assertRaisesRegex(ValueError, 'never checks'):
            joint.evaluate_joint_solution(self.poses, self.G, self.context)
        self.context = copy.deepcopy(self.base_context)
        self.context['check_observations'].pop()
        with self.assertRaisesRegex(ValueError, 'count differs'):
            joint.evaluate_joint_solution(self.poses, self.G, self.context)

    def test_optimizer_failure_is_rejected_even_when_residuals_are_good(self):
        result = joint.evaluate_joint_solution(self.poses, self.G, self.context, solver_success=False)
        self.assertFalse(result['accepted'])
        self.assertIn('joint_optimizer_failed', result['failures'])
        self.assertLess(result['check_statistics']['xyz_rmse_m'], 1e-7)

    def test_acceptance_limits_cannot_be_relaxed_after_preparation(self):
        self.context['limits']['maximum_horizontal_rmse_m'] = 10.
        with self.assertRaisesRegex(ValueError, 'acceptance limits changed'):
            joint.evaluate_joint_solution(self.poses, self.G, self.context)


if __name__ == '__main__':
    unittest.main()
