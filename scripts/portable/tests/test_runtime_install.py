"""Filesystem-only checks; no compiled library, CUDA, ROS, or map is executed."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install_runtime as installer
from verify_bundle import sha, verify


class RuntimeInstallation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.oldroot = installer.ROOT
        installer.ROOT = self.root
        for rel in installer.ARTIFACTS | {'runtime/cupoch_patched/build_provenance.json',
                'vendor/gpu/SOURCE_MANIFEST.json', 'scripts/portable/build_gpu.py',
                'tools/stop_go/strict_normal_cuda.cu', 'tools/stop_go/ray_cuda.cu'}:
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b'{}' if p.suffix == '.json' else b'old')
        binding = {rel: sha(self.root / rel) for rel in installer.ARTIFACTS if rel.startswith('runtime/')}
        binding['runtime/cupoch_patched/build_provenance.json'] = sha(self.root / 'runtime/cupoch_patched/build_provenance.json')
        (self.root / 'tools/stop_go/gpu_runtime_binding.py').write_text('RUNTIME_SHA256 = ' + repr(binding))
        self.code = {str(p.relative_to(self.root)): sha(p) for p in self.root.rglob('*') if p.is_file()}
        (self.root / 'source_snapshot.json').write_text(json.dumps({'source_sha256': self.code}))
        self.code['source_snapshot.json'] = sha(self.root / 'source_snapshot.json')
        (self.root / 'PORTABLE_MANIFEST.json').write_text(json.dumps({'files': self.code}))
        cuda = self.root / 'fake_cuda/lib64/libcudart.so'
        cuda.parent.mkdir(parents=True)
        cuda.write_bytes(b'not executed')
        artifacts = {}
        for i, rel in enumerate(sorted(installer.ARTIFACTS)):
            p = self.root / 'build/portable/artifacts' / str(i)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b'new' + bytes([i]))
            artifacts[rel] = {'path': str(p), 'sha256': sha(p)}
        self.receipt = self.root / 'build/portable/gpu_build.json'
        record = {'schema': 'hdmap_humble_gpu_build_v1', 'status': 'built',
            'python': {'major_minor': [3,10]}, 'source_snapshot_sha256': sha(self.root / 'source_snapshot.json'),
            'vendor_manifest_sha256': sha(self.root / 'vendor/gpu/SOURCE_MANIFEST.json'),
            'build_script_sha256': sha(self.root / 'scripts/portable/build_gpu.py'),
            'kernel_source_sha256': {r: sha(self.root / r) for r in ('tools/stop_go/strict_normal_cuda.cu','tools/stop_go/ray_cuda.cu')},
            'source_files_reverified_after_build': True, 'cuda_root': str(cuda.parents[1]),
            'cuda_arch': '89', 'artifacts': artifacts}
        self.receipt.write_text(json.dumps(record))

    def tearDown(self):
        installer.ROOT = self.oldroot
        self.temp.cleanup()

    def run_install(self):
        with patch.object(sys, 'argv', ['install_runtime.py','--receipt', str(self.receipt)]), redirect_stdout(io.StringIO()):
            installer.main()

    def test_install_refreshes_both_bindings_and_preserves_backup(self):
        self.run_install()
        verify(self.root)
        for rel in installer.ARTIFACTS:
            self.assertTrue((self.root / rel).read_bytes().startswith(b'new'))
        self.assertEqual(len(list((self.root / 'build/portable/runtime_backups').iterdir())), 1)

    def test_changed_artifact_rejected_before_install(self):
        record = json.loads(self.receipt.read_text())
        Path(next(iter(record['artifacts'].values()))['path']).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'artifact'):
            self.run_install()
        self.assertFalse((self.root / 'build/portable/runtime_backups').exists())

    def test_changed_project_rejected(self):
        (self.root / 'tools/stop_go/ray_cuda.cu').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.run_install()

    def test_metadata_write_failure_rolls_back_all_files(self):
        original = installer.atomic_bytes
        def fail_metadata(path, data):
            if path.name == 'source_snapshot.json' and b'portable_runtime_rebuild' in data:
                raise OSError('simulated write failure')
            original(path, data)
        with patch.object(installer, 'atomic_bytes', side_effect=fail_metadata), self.assertRaises(OSError):
            self.run_install()
        verify(self.root)
        for rel in installer.ARTIFACTS:
            self.assertEqual((self.root / rel).read_bytes(), b'old')


if __name__ == '__main__':
    unittest.main()
