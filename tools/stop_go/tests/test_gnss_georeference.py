import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gnss_georeference import (antenna_map_point, ecef_to_lla, enu_to_lla,
    fit_georeference, geo_to_map, lla_to_ecef, lla_to_enu, main, transform_points)


class GNSSGeoreferenceTests(unittest.TestCase):
    def setUp(self):
        self.origin = np.array([30.4, 114.26, 27.3])
        self.lever = np.array([1.2, -.3, .7])
        self.transform = np.eye(4)
        self.transform[:3, :3] = Rotation.from_euler('xyz', [4, -2, 33], degrees=True).as_matrix()
        self.transform[:3, 3] = [30, -10, 2]
        self.poses = {}
        self.anchors = []
        for i, angle in enumerate(np.linspace(0, 2*np.pi, 30, endpoint=False)):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler('xyz', [.01*np.cos(angle), .02*np.sin(angle), angle]).as_matrix()
            pose[:3, 3] = [100*np.cos(angle), 70*np.sin(angle), 2*np.sin(2*angle)+3*np.cos(angle)]
            key = ('run05_rtk', f'S{i:04d}')
            self.poses[key] = pose
            antenna = antenna_map_point(pose, self.lever)
            lla = enu_to_lla(transform_points(antenna, self.transform), self.origin)
            self.anchors.append(dict(session=key[0], station_id=key[1], eligible=True,
                latitude_deg=lla[0], longitude_deg=lla[1], ellipsoid_height_m=lla[2]))
        self.kw = dict(lever_arm_lidar_m=self.lever, datum='WGS84', datum_confirmed=True,
                       lever_arm_confirmed=True)

    @staticmethod
    def lla(anchor):
        return np.array([anchor[k] for k in ('latitude_deg','longitude_deg','ellipsoid_height_m')])

    def shift_anchor(self, anchor, shift):
        xyz = lla_to_enu(self.lla(anchor), self.origin)
        lla = enu_to_lla(xyz + np.asarray(shift), self.origin)
        anchor.update(latitude_deg=lla[0], longitude_deg=lla[1], ellipsoid_height_m=lla[2])

    def test_wgs84_axes_poles_and_round_trip_keep_double_precision(self):
        np.testing.assert_allclose(lla_to_ecef([0,0,0]), [6378137,0,0], atol=1e-9)
        values = np.array([[30.4,114.26,27.3], [-22,-115,-45], [89.999,10,2000],
                           [90,0,0], [-90,0,15]])
        ecef = lla_to_ecef(values)
        self.assertEqual(ecef.dtype, np.float64)
        np.testing.assert_allclose(ecef_to_lla(ecef), values, atol=2e-7)
        enu = np.array([[10,20,5], [-150,300,-3]])
        np.testing.assert_allclose(lla_to_enu(enu_to_lla(enu,self.origin),self.origin),enu,atol=2e-8)
        with self.assertRaises(ValueError): lla_to_ecef([91,0,0])
        with self.assertRaises(ValueError): ecef_to_lla([0,0,0])

    def test_rigid_association_compensates_rotating_lever_and_preserves_road_heights(self):
        snapshot = {key: value.copy() for key,value in self.poses.items()}
        result = fit_georeference(self.poses, self.anchors,
            lever_arm_source='user_approximate_measurement',lever_arm_uncertainty_m=None,**self.kw)
        self.assertTrue(result['accepted'], result['failures'])
        self.assertEqual(result['scale'],1.)
        self.assertEqual(result['lever_arm_source'],'user_approximate_measurement')
        self.assertEqual(result['lever_arm_accuracy_status'],'unknown')
        self.assertTrue(any('constant lever-arm error' in item for item in result['limitations']))
        self.assertLess(result['check_statistics']['xyz_rmse_m'],1e-7)
        self.assertEqual(len(result['check_geometry_enu']['bbox_min_m']),3)
        self.assertGreater(result['fit_geometry_map']['noncollinearity_condition'],1.)
        self.assertIn('other roads',result['spatial_acceptance_scope'])
        actual = geo_to_map(np.asarray([self.lla(a) for a in self.anchors]), result)
        expected = np.asarray([antenna_map_point(self.poses[(a['session'],a['station_id'])],self.lever) for a in self.anchors])
        np.testing.assert_allclose(actual,expected,atol=1e-7)
        self.assertGreater(np.ptp(actual[:,2]),7.)
        for key in snapshot: np.testing.assert_array_equal(self.poses[key],snapshot[key])
        wrong = dict(self.kw,lever_arm_lidar_m=[0,0,0])
        rejected = fit_georeference(self.poses,self.anchors,**wrong)
        self.assertFalse(rejected['accepted'])

    def cgcs_anchors(self):
        anchors = copy.deepcopy(self.anchors)
        for anchor in anchors:
            point = antenna_map_point(self.poses[(anchor['session'], anchor['station_id'])], self.lever)
            lla = enu_to_lla(transform_points(point, self.transform), self.origin, 'CGCS2000')
            anchor.update(latitude_deg=lla[0], longitude_deg=lla[1], ellipsoid_height_m=lla[2],
                          datum='CGCS2000', datum_reference_epoch=2000.0)
        return anchors

    def test_cgcs2000_rigid_association_and_live_conversion_use_declared_ellipsoid(self):
        anchors = self.cgcs_anchors()
        kw = dict(self.kw, datum='CGCS2000', datum_reference_epoch=2000.0,
                  datum_source={'service': 'synthetic_same_frame'})
        result = fit_georeference(self.poses, anchors, **kw)
        self.assertTrue(result['accepted'], result['failures'])
        self.assertEqual(result['datum_reference_epoch'], 2000.0)
        self.assertEqual(result['ellipsoid_parameters']['inverse_flattening'], 298.257222101)
        self.assertFalse(result['datum_conversion_applied'])
        expected = [antenna_map_point(self.poses[(a['session'], a['station_id'])], self.lever) for a in anchors]
        actual = geo_to_map([self.lla(a) for a in anchors], result, input_datum='CGCS2000', input_reference_epoch=2000.0)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        with self.assertRaisesRegex(ValueError, 'input datum'):
            geo_to_map(self.origin, result, input_datum='WGS84')
        with self.assertRaisesRegex(ValueError, 'reference epoch'):
            geo_to_map(self.origin, result, input_reference_epoch=2005.0)
        for changes in ({'datum': 'WGS84'}, {'datum_reference_epoch': 2005.0}, {'datum': None}):
            broken = copy.deepcopy(anchors)
            broken[0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                fit_georeference(self.poses, broken, **kw)
        broken = copy.deepcopy(anchors)
        del broken[0]['datum']
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            fit_georeference(self.poses, broken, **kw)

    def test_independent_check_errors_cannot_influence_fit_or_origin(self):
        check_keys = [('run05_rtk',f'S{i:04d}') for i in (0,10,20)]
        good = fit_georeference(self.poses,self.anchors,held_out_keys=check_keys,**self.kw)
        corrupted = copy.deepcopy(self.anchors)
        for i in (0,10,20): self.shift_anchor(corrupted[i],[2,1,1])
        bad = fit_georeference(self.poses,corrupted,held_out_keys=check_keys,**self.kw)
        self.assertTrue(good['accepted'])
        self.assertFalse(bad['accepted'])
        self.assertIn('check_horizontal_rmse_m_exceeded',bad['failures'])
        self.assertEqual(bad['origin_lla'],good['origin_lla'])
        np.testing.assert_array_equal(bad['T_enu_from_map'],good['T_enu_from_map'])
        self.assertEqual(bad['check_statistics']['count'],3)
        self.assertFalse(bad['check_outlier_removal'])

    def test_training_outliers_are_robustly_rejected_without_dropping_checks(self):
        check_keys = [('run05_rtk',f'S{i:04d}') for i in (0,10,20)]
        corrupted = copy.deepcopy(self.anchors)
        for i in (4,17): self.shift_anchor(corrupted[i],[25,-35,10])
        result = fit_georeference(self.poses,corrupted,held_out_keys=check_keys,**self.kw)
        self.assertTrue(result['accepted'],result['failures'])
        self.assertEqual(set(result['fit_outlier_station_keys']),{'run05_rtk/S0004','run05_rtk/S0017'})
        self.assertLess(result['check_statistics']['xyz_rmse_m'],1e-7)

    def test_missing_unconfirmed_and_unsupported_inputs_never_enable_live_conversion(self):
        for changes in ({'lever_arm_lidar_m':None}, {'lever_arm_confirmed':False},
                        {'datum_confirmed':False}, {'datum':'CGCS2000'}):
            with self.subTest(changes=changes):
                result = fit_georeference(self.poses,self.anchors,**dict(self.kw,**changes))
                self.assertFalse(result['accepted'])
                with self.assertRaisesRegex(ValueError,'accepted'): geo_to_map(self.origin,result)
        missing=fit_georeference(self.poses,self.anchors,**dict(self.kw,lever_arm_lidar_m=None))
        self.assertEqual(missing['status'],'pending_calibration')
        self.assertIsNone(missing['T_enu_from_map'])
        with self.assertRaisesRegex(ValueError,'duplicate GNSS'):
            fit_georeference(self.poses,self.anchors+[self.anchors[0]],**self.kw)

    def test_collinear_and_small_baseline_routes_do_not_manufacture_observability(self):
        for scale in (1.,.001):
            poses, anchors = {}, []
            for i in range(15):
                pose=np.eye(4);pose[:3,3]=[i*scale,0,0]
                key=('line',str(i));poses[key]=pose
                lla=enu_to_lla([i*scale,0,0],self.origin)
                anchors.append(dict(session=key[0],station_id=key[1],eligible=True,
                    latitude_deg=lla[0],longitude_deg=lla[1],ellipsoid_height_m=lla[2]))
            result=fit_georeference(poses,anchors,**dict(self.kw,lever_arm_lidar_m=[0,0,0]))
            self.assertFalse(result['accepted'])
            self.assertTrue(any('degenerate' in failure for failure in result['failures']))

    def test_removed_or_ineligible_stations_are_reported_and_no_pose_index_join_is_used(self):
        poses=dict(self.poses);poses.pop(('run05_rtk','S0003'))
        anchors=copy.deepcopy(self.anchors);anchors[7]['eligible']=False
        result=fit_georeference(poses,list(reversed(anchors)),**self.kw)
        self.assertTrue(result['accepted'],result['failures'])
        excluded={row['station']:row['reason'] for row in result['excluded_stations']}
        self.assertEqual(excluded['run05_rtk/S0003'],'station_not_in_registered_map')
        self.assertEqual(excluded['run05_rtk/S0007'],'GNSS_anchor_not_eligible')
        broken=copy.deepcopy(result);broken['T_map_from_enu'][0][0]*=2
        with self.assertRaises(ValueError):geo_to_map(self.origin,broken)

    def test_cli_pending_then_lever_override_preserves_input_and_binds_map_and_poses(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);pose_file=folder/'poses.csv';anchor_file=folder/'anchors.json'
            output=folder/'georeference.json';map_file=folder/'static_map.pcd';map_file.write_bytes(b'test-map-content')
            fields=['session','station_id','x','y','z','roll','pitch','yaw']
            with pose_file.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
                for key,pose in self.poses.items():
                    values=[*pose[:3,3],*Rotation.from_matrix(pose[:3,:3]).as_euler('xyz')]
                    writer.writerow(dict(zip(fields,[*key,*values])))
            data=dict(schema_version=1,datum='WGS84',datum_confirmed=True,
                      lever_arm_lidar_m=None,lever_arm_confirmed=False,stations=self.anchors)
            anchor_file.write_text(json.dumps(data));original=anchor_file.read_bytes()
            args=['--poses',str(pose_file),'--anchors',str(anchor_file),'--output',str(output),'--map-file',str(map_file)]
            with contextlib.redirect_stdout(io.StringIO()): self.assertEqual(main(args),2)
            pending=json.loads(output.read_text());self.assertFalse(pending['accepted'])
            self.assertEqual(pending['status'],'pending_calibration')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args+['--lever-arm',*map(str,self.lever)]),0)
            accepted=json.loads(output.read_text());self.assertTrue(accepted['accepted'])
            self.assertEqual(accepted['lever_arm_provenance']['source'],'explicit_cli_override')
            self.assertEqual(anchor_file.read_bytes(),original)
            self.assertEqual(set(accepted['bindings']),{'station_poses','anchors','static_map'})
            self.assertEqual(accepted['bindings']['static_map']['path'],str(map_file))
            self.assertEqual(len(accepted['bindings']['station_poses']['sha256']),64)
            self.assertTrue((folder/'georeference_report.json').is_file())
            # The same CLI propagates CGCS metadata and refuses a stale WGS ellipsoid label.
            data.update(datum='CGCS2000', datum_reference_epoch=2000.0,
                        datum_source={'provider': 'synthetic CGCS2000 test'}, stations=self.cgcs_anchors())
            anchor_file.write_text(json.dumps(data))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args+['--lever-arm', *map(str, self.lever)]), 0)
            cgcs = json.loads(output.read_text())
            self.assertEqual(cgcs['datum'], 'CGCS2000')
            self.assertEqual(cgcs['datum_reference_epoch'], 2000.0)
            self.assertEqual(cgcs['datum_source'], data['datum_source'])
            self.assertEqual(cgcs['ellipsoid_parameters']['inverse_flattening'], 298.257222101)
            self.assertEqual(len(cgcs['datum_module_sha256']), 64)
            data['ellipsoid'] = 'WGS84'
            anchor_file.write_text(json.dumps(data))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args+['--lever-arm', *map(str, self.lever)]), 1)
            self.assertIn('disagrees', json.loads(output.read_text())['failures'][0])


if __name__ == '__main__':
    unittest.main()
