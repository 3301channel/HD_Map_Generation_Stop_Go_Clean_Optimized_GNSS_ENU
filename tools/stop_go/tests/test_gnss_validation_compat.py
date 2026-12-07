"""Georeference statuses keep geometric validation usable without granting release."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation_provenance import (ProvenanceError, digest, load_build_evidence,
                                   check_independence)
from gnss_map_marker import load_bound_georeference
from localization_provenance import load_localization_references


class GeographicStatusValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.cloud = self.root / 'station.pcd'; self.cloud.write_bytes(b'bound station geometry')
        self.map = self.root / 'static_map.pcd'; self.map.write_bytes(b'bound fused geometry')
        self.manifest = self.root / 'station_clouds.json'
        station = {'station_id': 'S0000', 'physical_station_id': 'run05_rtk/S0000',
                   'cloud': str(self.cloud), 'cloud_sha256': digest(self.cloud),
                   'source_provenance': {
                       'schema_version': 1, 'bag': str(self.root / 'source_bag'),
                       'storage_files_sha256': [{'sha256': 'a' * 64}],
                       'pointcloud_frame_sha256': ['b' * 64], 'bag_content_sha256': 'c' * 64,
                       'frame_hash_scope': 'all_lidar_messages_before_trimming'}}
        self.manifest.write_text(json.dumps({'session': 'run05_rtk', 'stations': [station]}))
        self.imported = self.root / 'import_report.json'
        self.imported.write_text(json.dumps({'status': 'complete', 'sessions': [
            {'session': 'run05_rtk', 'manifest': str(self.manifest)}]}))
        self.report = {'status': 'candidate_map_complete', 'stage': 'complete',
                       'release_approved': False, 'independent_validation': 'not_run',
                       'files': {'static_map': str(self.map)},
                       'files_sha256': {'static_map': digest(self.map)},
                       'import_report': str(self.imported), 'import_report_sha256': digest(self.imported),
                       'source_manifest_sha256': {str(self.manifest): digest(self.manifest)}}
        self.path = self.root / 'build_report.json'
        self.poses = self.root / 'station_poses.csv'
        self.poses.write_text('node_id,session,station_id,physical_station_id,cloud,x,y,z,roll,pitch,yaw\n'
                              f'0,run05_rtk,S0000,run05_rtk/S0000,{self.cloud},1,2,3,0,0,0\n')
        self.fusion = self.root / 'map_report.json'
        self.fusion.write_text(json.dumps({'status': 'complete', 'quality_passed': True,
            'station_poses': str(self.poses), 'station_poses_sha256': digest(self.poses),
            'files': {'static_map': str(self.map)}, 'station_nodes': 1}))
        self.registration = self.root / 'registration_report.json'
        self.registration.write_text(json.dumps({'optimizer_success': True, 'nodes': 1}))
        self.report.update(station_poses=str(self.poses), station_poses_sha256=digest(self.poses),
                           map_report=str(self.fusion), map_report_sha256=digest(self.fusion),
                           registration_report=str(self.registration),
                           registration_report_sha256=digest(self.registration))

    def tearDown(self):
        self.directory.cleanup()

    def load(self):
        self.path.write_text(json.dumps(self.report))
        return load_build_evidence(self.path)

    def test_all_complete_geometry_statuses_can_enter_independent_validation(self):
        for status in ('candidate_map_complete', 'candidate_map_complete_georeference_pending',
                       'georeferenced_candidate_map_complete'):
            with self.subTest(status=status):
                self.report['status'] = status
                evidence = self.load()
                self.assertEqual(evidence['map'], str(self.map))
                self.assertEqual(len(evidence['stations']), 1)
                self.assertFalse(evidence['build_report']['release_approved'])
                self.assertEqual(evidence['build_report']['independent_validation'], 'not_run')
                unchanged = json.loads(self.path.read_text())
                self.assertEqual(unchanged, self.report)

    def test_new_statuses_do_not_bypass_map_hash_or_source_bindings(self):
        for status in ('candidate_map_complete_georeference_pending', 'georeferenced_candidate_map_complete'):
            with self.subTest(status=status):
                self.report['status'] = status
                original = self.map.read_bytes(); self.map.write_bytes(b'replaced map')
                with self.assertRaises(ProvenanceError): self.load()
                self.map.write_bytes(original)
                original = self.manifest.read_bytes(); self.manifest.write_bytes(b'{}')
                with self.assertRaises(ProvenanceError): self.load()
                self.manifest.write_bytes(original)

    def test_georeference_acceptance_does_not_create_independent_captures(self):
        self.report['status'] = 'georeferenced_candidate_map_complete'
        evidence = self.load()
        independence = check_independence(evidence['stations'], evidence['stations'], evidence['map'])
        self.assertFalse(independence['independence_verified'])
        self.assertTrue(independence['overlaps'])

    def test_pending_geometry_is_usable_for_geometric_checks_but_not_live_gnss(self):
        self.report['status'] = 'candidate_map_complete_georeference_pending'
        self.assertEqual(len(self.load()['stations']), 1)
        geo = self.root / 'georeference.json'
        geo.write_text(json.dumps({'accepted': False, 'status': 'pending_calibration'}))
        with self.assertRaisesRegex(ValueError, 'accepted'):
            load_bound_georeference(geo)

    def test_running_failed_partial_and_extract_only_are_still_rejected(self):
        for status in ('running', 'failed', 'extraction_complete', 'inventory_complete',
                       'partial', 'georeference_complete', None):
            with self.subTest(status=status):
                self.report['status'] = status
                with self.assertRaises(ProvenanceError): self.load()

    def test_all_complete_states_can_load_bound_original_scan_origins(self):
        for status in ('candidate_map_complete', 'candidate_map_complete_georeference_pending',
                       'georeferenced_candidate_map_complete'):
            with self.subTest(status=status):
                self.report['status'] = status
                evidence = self.load()
                references, binding = load_localization_references(evidence)
                self.assertEqual(len(references), 1)
                self.assertEqual(references[0]['session'], 'run05_rtk')
                self.assertEqual(references[0]['cloud'], str(self.cloud))
                self.assertEqual(references[0]['map_from_station'][:3, 3].tolist(), [1., 2., 3.])
                self.assertEqual(binding['station_poses_sha256'], digest(self.poses))
                self.assertFalse(evidence['build_report']['release_approved'])

    def test_new_states_still_reject_changed_pose_fusion_or_registration(self):
        for status in ('candidate_map_complete_georeference_pending', 'georeferenced_candidate_map_complete'):
            self.report['status'] = status
            for file in (self.poses, self.fusion, self.registration):
                with self.subTest(status=status, file=file.name):
                    evidence = self.load()
                    original = file.read_bytes(); file.write_bytes(b'changed evidence')
                    with self.assertRaises(ProvenanceError): load_localization_references(evidence)
                    file.write_bytes(original)

    def test_georeferenced_state_does_not_bypass_failed_fusion_gate(self):
        self.report['status'] = 'georeferenced_candidate_map_complete'
        fusion = json.loads(self.fusion.read_text())
        fusion['quality_passed'] = False
        self.fusion.write_text(json.dumps(fusion))
        self.report['map_report_sha256'] = digest(self.fusion)
        with self.assertRaisesRegex(ProvenanceError, 'fusion report'):
            load_localization_references(self.load())


if __name__ == '__main__':
    unittest.main()
