import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_vehicle_map import attach_georeference, digest, parser
from finish_vehicle_georeference import validate_build


class GeographicPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.files = {}
        for key in ('station_poses', 'static_map', 'anchors'):
            path = self.root / key
            path.write_text(key)
            self.files[key] = str(path)
        self.report = dict(status='candidate_map_complete',
            station_poses=self.files['station_poses'],
            files={'static_map': self.files['static_map']},
            gnss={'anchors': self.files['anchors']}, release_approved=False,
            independent_validation='not_run')
        self.artifact = dict(accepted=True, status='accepted',
            bindings={key: dict(path=path, sha256=digest(path)) for key, path in self.files.items()})

    def write_artifact(self):
        path = self.root / 'georeference.json'
        path.write_text(json.dumps(self.artifact))
        return path

    def test_georeference_requires_own_map_and_pose_hashes(self):
        self.artifact['bindings']['static_map']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'static_map binding'):
            attach_georeference(self.report, self.write_artifact(), 0)
        self.assertEqual(self.report['status'], 'candidate_map_complete')

    def test_pending_calibration_is_not_accepted_or_deployment_release(self):
        self.artifact.update(accepted=False, status='pending_calibration')
        attach_georeference(self.report, self.write_artifact(), 2)
        self.assertEqual(self.report['status'], 'candidate_map_complete_georeference_pending')
        self.assertFalse(self.report['georeference']['accepted'])
        self.assertFalse(self.report['release_approved'])
        self.assertEqual(self.report['independent_validation'], 'not_run')

    def test_rejected_or_inconsistent_exit_is_not_success(self):
        self.artifact.update(accepted=False, status='rejected')
        with self.assertRaises(ValueError):
            attach_georeference(self.report, self.write_artifact(), 0)
        with self.assertRaises(ValueError):
            attach_georeference(self.report, self.write_artifact(), 2)

    def test_accepted_geography_does_not_claim_independent_map_release(self):
        attach_georeference(self.report, self.write_artifact(), 0)
        self.assertEqual(self.report['status'], 'georeferenced_candidate_map_complete')
        self.assertFalse(self.report['release_approved'])
        self.assertEqual(self.report['independent_validation'], 'not_run')

    def test_attached_coordinate_frame_names_the_actual_datum(self):
        for datum in ('WGS84', 'CGCS2000'):
            self.artifact['datum'] = datum
            attach_georeference(self.report, self.write_artifact(), 0)
            self.assertIn('rigid ' + datum + ' ENU', self.report['coordinate_frame'])

    def test_finish_cannot_calibrate_an_incomplete_or_failed_map(self):
        for status in ('running', 'failed', 'candidate_map_complete_georeference_pending'):
            (self.root / 'build_report.json').write_text(json.dumps(dict(status=status,stage='registration')))
            with self.assertRaisesRegex(ValueError, 'must be complete'):
                validate_build(self.root)

    def test_gnss_is_opt_in_and_uses_a_separate_config(self):
        args = parser().parse_args(['--output-dir', 'unused'])
        self.assertIsNone(args.gnss_config)
        args = parser().parse_args(['--output-dir', 'unused', '--gnss-config', 'gnss.json'])
        self.assertEqual(args.gnss_config, Path('gnss.json'))
        self.assertIsNone(args.motion_priors)


if __name__ == '__main__':
    unittest.main()
