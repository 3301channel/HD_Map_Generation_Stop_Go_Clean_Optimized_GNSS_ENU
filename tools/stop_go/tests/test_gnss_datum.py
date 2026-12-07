"""Independent same-datum PROJ comparisons; never test a datum ballpark transform."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
try:
    import pyproj
except ImportError:
    pyproj = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gnss_datum import (datum_metadata, ecef_to_lla, enu_to_lla, lla_to_ecef,
                        lla_to_enu, validate_anchor_datum, validate_artifact_datum)


class DatumGeometryTests(unittest.TestCase):
    def setUp(self):
        self.lla = np.array([[30.4, 114.26, 27.3], [-22., -115., -45.],
                             [89.999, 10., 2000.], [90., 0., 0.], [-90., 0., 15.],
                             [0., 180., 0.], [0., -180., 5000.]])

    def test_both_ellipsoid_round_trips_poles_and_shapes(self):
        for datum in ('WGS84', 'CGCS2000'):
            with self.subTest(datum=datum):
                xyz = lla_to_ecef(self.lla, datum)
                self.assertEqual(xyz.dtype, np.float64)
                np.testing.assert_allclose(ecef_to_lla(xyz, datum), self.lla, atol=2e-8)
                origin = [30.4, 114.26, 27.3]
                enu = np.array([[.02, -.01, .003], [500., -1200., 30.], [0., 0., 0.]])
                np.testing.assert_allclose(lla_to_enu(enu_to_lla(enu, origin, datum), origin, datum), enu, atol=3e-8)
        for function, value in ((lla_to_ecef, self.lla), (ecef_to_lla, [6378137, 0, 0])):
            with self.assertRaisesRegex(ValueError, 'unsupported'):
                function(value, 'unknown')
        # Different ellipsoids have different Earth-centred geometry, even at identical LLA.
        self.assertGreater(np.linalg.norm(lla_to_ecef(self.lla[0], 'CGCS2000') -
                                          lla_to_ecef(self.lla[0], 'WGS84')), 1e-5)

    @unittest.skipIf(pyproj is None, 'independent PROJ check needs pyproj (available in /usr/bin/python3)')
    def test_independent_epsg_same_frame_ecef_and_topocentric(self):
        for datum, geographic, geocentric, ellps, rf in (
                ('WGS84', 4979, 4978, 'WGS84', 298.257223563),
                ('CGCS2000', 4480, 4479, 'GRS80', 298.257222101)):
            with self.subTest(datum=datum):
                crs = pyproj.CRS.from_epsg(geographic)
                self.assertEqual(crs.ellipsoid.semi_major_metre, 6378137.)
                self.assertEqual(crs.ellipsoid.inverse_flattening, rf)
                forward = pyproj.Transformer.from_crs(crs, geocentric, always_xy=True)
                expected = np.column_stack(forward.transform(self.lla[:, 1], self.lla[:, 0], self.lla[:, 2]))
                np.testing.assert_allclose(lla_to_ecef(self.lla, datum), expected, atol=2e-8, rtol=0)
                inverse = pyproj.Transformer.from_crs(geocentric, crs, always_xy=True)
                lon, lat, height = inverse.transform(*expected.T)
                np.testing.assert_allclose(ecef_to_lla(expected, datum), np.column_stack((lat, lon, height)), atol=2e-7, rtol=0)
                origin = [30.4, 114.26, 27.3]
                local = np.array([[30.4001, 114.2599, 29.3], [30.41, 114.26, 40.]])
                pipeline = pyproj.Transformer.from_pipeline(
                    f'+proj=pipeline +step +proj=cart +ellps={ellps} '
                    f'+step +proj=topocentric +ellps={ellps} +lat_0={origin[0]} +lon_0={origin[1]} +h_0={origin[2]}')
                expected_enu = np.column_stack(pipeline.transform(local[:, 1], local[:, 0], local[:, 2]))
                np.testing.assert_allclose(lla_to_enu(local, origin, datum), expected_enu, atol=2e-8, rtol=0)

    def test_no_implicit_cgcs_frame_and_no_mixed_or_relabelled_geometry(self):
        metadata = datum_metadata('CGCS2000', 2000.0, {'provider': 'test'})
        self.assertFalse(metadata['datum_conversion_applied'])
        for datum, epoch, source in [('CGCS2000', None, 'test'), ('CGCS2000', 2005., 'test'),
                                      ('CGCS2000', 2000., None), ('WGS84', True, 'test')]:
            with self.assertRaises(ValueError): datum_metadata(datum, epoch, source)
        for row in ({}, {'datum': 'WGS84'}, {'datum': 'CGCS2000'},
                    {'datum': 'CGCS2000', 'datum_reference_epoch': 2005.0}):
            with self.assertRaises(ValueError): validate_anchor_datum(row, metadata)
        validate_anchor_datum({'datum': 'CGCS2000', 'datum_reference_epoch': 2000.0}, metadata)
        validate_anchor_datum({}, datum_metadata('WGS84'))
        corrupt = copy.deepcopy(metadata)
        corrupt['ellipsoid_parameters']['inverse_flattening'] = 298.257223563
        with self.assertRaises(ValueError): validate_artifact_datum(corrupt)


if __name__ == '__main__':
    unittest.main()
