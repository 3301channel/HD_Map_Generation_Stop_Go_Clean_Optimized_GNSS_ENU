"""Resume must verify raw visibility bytes even when active stages are skipped."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gnss_joint_evidence import verify_unchanged
from refine_gnss_joint import bind_visibility_inputs
from validation_provenance import digest


class GNSSJointVisibilityBindingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.visibility_dir = self.root / 'visibility'
        self.visibility_dir.mkdir()
        self.frame = self.visibility_dir / 'frame_000.npz'
        # This layer authenticates bytes; decoding raw rays is tested elsewhere.
        self.frame_bytes = b'original immutable raw frame bytes'
        self.frame.write_bytes(self.frame_bytes)
        self.visibility_manifest = self.visibility_dir / 'manifest.json'
        self.node = SimpleNamespace(
            manifest_dir=self.root, visibility_required=True, visibility_record={})
        self.write_visibility([{'file': self.frame.name, 'sha256': digest(self.frame)}])
        self.station_manifest = self.root / 'stations.json'
        self.station_manifest.write_text(json.dumps({
            'session': 'synthetic', 'stations': [{
                'station_id': 'S0000', 'visibility': self.node.visibility_record['visibility']}]}))
        self.station_sha = digest(self.station_manifest)

    def write_visibility(self, frames):
        self.visibility_manifest.write_text(json.dumps({'frames': frames}))
        self.node.visibility_record['visibility'] = {
            'manifest': str(self.visibility_manifest.relative_to(self.root)),
            'sha256': digest(self.visibility_manifest)}

    def test_resume_checks_frame_and_sidecar_bytes_with_unchanged_station_manifest(self):
        inputs = {str(self.station_manifest): self.station_sha}
        bind_visibility_inputs(self.node, inputs)
        self.assertEqual(inputs[str(self.frame)], digest(self.frame))
        self.assertEqual(inputs[str(self.visibility_manifest)], digest(self.visibility_manifest))
        # The wrapper persists this dictionary and reloads it on --resume.
        restored = json.loads(json.dumps(inputs))
        verify_unchanged(restored)
        sidecar_sha = digest(self.visibility_manifest)

        self.frame.write_bytes(b'changed raw frame with unchanged parent receipts')
        self.assertEqual(digest(self.station_manifest), self.station_sha)
        self.assertEqual(digest(self.visibility_manifest), sidecar_sha)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            verify_unchanged(restored)

        self.frame.write_bytes(self.frame_bytes)
        verify_unchanged(restored)
        self.visibility_manifest.write_text(self.visibility_manifest.read_text() + '\n')
        self.assertEqual(digest(self.station_manifest), self.station_sha)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            verify_unchanged(restored)

    def test_required_raw_reference_empty_frames_and_missing_frame_fail(self):
        with self.subTest(missing='reference'):
            self.node.visibility_record = {}
            with self.assertRaisesRegex(ValueError, 'lacks raw visibility reference'):
                bind_visibility_inputs(self.node, {})
        with self.subTest(missing='frame_list'):
            self.write_visibility([])
            with self.assertRaisesRegex(ValueError, 'no frame files'):
                bind_visibility_inputs(self.node, {})
        with self.subTest(missing='frame_bytes'):
            self.write_visibility([{'file': self.frame.name, 'sha256': digest(self.frame)}])
            inputs = {}
            bind_visibility_inputs(self.node, inputs)
            self.frame.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_unchanged(inputs)

    def test_escaping_symlink_and_duplicate_frame_paths_fail(self):
        outside = self.root / 'outside.npz'
        outside.write_bytes(b'not part of this station visibility directory')
        alias = self.visibility_dir / 'alias.npz'
        alias.symlink_to(outside)
        bad_frames = {
            'parent_escape': [{'file': '../outside.npz', 'sha256': digest(outside)}],
            'absolute_escape': [{'file': str(outside), 'sha256': digest(outside)}],
            'symlink_escape': [{'file': alias.name, 'sha256': digest(outside)}],
            'duplicate': [
                {'file': self.frame.name, 'sha256': digest(self.frame)},
                {'file': './' + self.frame.name, 'sha256': digest(self.frame)}],
        }
        for reason, frames in bad_frames.items():
            with self.subTest(reason=reason):
                self.write_visibility(frames)
                with self.assertRaisesRegex(ValueError, 'unsafe or duplicate'):
                    bind_visibility_inputs(self.node, {})


if __name__ == '__main__':
    unittest.main()
