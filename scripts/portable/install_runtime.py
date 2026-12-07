#!/usr/bin/env python3
"""Install only the three artifacts produced by this bundle's GPU builder.

Preserves old files, rejects code drift, and updates artifact identities without
claiming numerical validation. Must run before a fresh mapping task, never while
mapping or refinement is using this project.
"""
import argparse
import ast
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pprint
import shutil
import sys
import tempfile

from verify_bundle import ROOT, sha, verify

ARTIFACTS = {
    'runtime/cupoch_patched/cupoch/cupoch.cpython-310-x86_64-linux-gnu.so',
    'tools/stop_go/libstrict_normal_cuda.so',
    'tools/stop_go/libray_cuda.so',
}
METADATA = {'runtime/cupoch_patched/build_provenance.json',
            'tools/stop_go/gpu_runtime_binding.py', 'source_snapshot.json', 'PORTABLE_MANIFEST.json'}


def atomic_bytes(path, content):
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    receipt_path = args.receipt.expanduser().resolve()
    build_root = ROOT / 'build/portable'
    if not receipt_path.is_relative_to(build_root.resolve()):
        raise ValueError('Receipt must be inside this project build/portable')
    lockpath = build_root / '.gpu_build.lock'
    with lockpath.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(ROOT)
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('schema') != 'hdmap_humble_gpu_build_v1' or receipt.get('status') != 'built':
            raise ValueError('Only a successful bundle GPU build receipt is accepted')
        if receipt.get('python', {}).get('major_minor') != [3, 10]:
            raise ValueError('GPU artifacts must use CPython 3.10')
        if receipt.get('source_snapshot_sha256') != sha(ROOT / 'source_snapshot.json'):
            raise ValueError('Project changed after compilation; rebuild against the current snapshot')
        if receipt.get('vendor_manifest_sha256') != sha(ROOT / 'vendor/gpu/SOURCE_MANIFEST.json'):
            raise ValueError('Vendor source manifest changed after compilation')
        if receipt.get('build_script_sha256') != sha(ROOT / 'scripts/portable/build_gpu.py'):
            raise ValueError('GPU build recipe changed after compilation')
        kernels = {'tools/stop_go/strict_normal_cuda.cu', 'tools/stop_go/ray_cuda.cu'}
        if set(receipt.get('kernel_source_sha256', {})) != kernels or any(sha(ROOT / rel) != expected for rel, expected in receipt['kernel_source_sha256'].items()):
            raise ValueError('Kernel source binding is missing or changed')
        if receipt.get('source_files_reverified_after_build') is not True:
            raise ValueError('Build did not finish its source integrity check')
        records = receipt.get('artifacts', {})
        if set(records) != ARTIFACTS:
            raise ValueError('Receipt must contain exactly Cupoch, normal and ray artifacts')
        for rel, info in records.items():
            origin = Path(info['path']).resolve()
            if not origin.is_relative_to(build_root.resolve()) or not origin.is_file() or sha(origin) != info['sha256']:
                raise ValueError('Invalid built artifact: ' + rel)
        cuda_root = Path(receipt['cuda_root']).resolve()
        if not (cuda_root / 'lib64/libcudart.so').is_file():
            raise ValueError('The recorded CUDA toolkit is unavailable')
        backup = build_root / 'runtime_backups' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        backup.mkdir(parents=True)
        paths = sorted(ARTIFACTS | METADATA)
        for rel in paths:
            dest = backup / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dest)
        (backup / 'build_receipt.json').write_bytes(receipt_path.read_bytes())
        try:
            for rel, info in records.items():
                atomic_bytes(ROOT / rel, Path(info['path']).read_bytes())
            provenance_path = ROOT / 'runtime/cupoch_patched/build_provenance.json'
            provenance = json.loads(provenance_path.read_text())
            provenance['portable_rebuild'] = dict(receipt, installed_utc=datetime.now(timezone.utc).isoformat(),
                receipt_sha256=sha(receipt_path), numerical_validation_performed=False,
                note='Original fields describe the historical binary; portable_rebuild describes the active rebuilt artifacts.')
            atomic_bytes(provenance_path, encode(provenance))
            binding_path = ROOT / 'tools/stop_go/gpu_runtime_binding.py'
            tree = ast.parse(binding_path.read_text())
            binding = next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'RUNTIME_SHA256' for t in node.targets))
            for rel in binding:
                binding[rel] = sha(ROOT / rel)
            atomic_bytes(binding_path, ('"""SHA-256 identity of the installed patched Cupoch runtime; see build provenance."""\nRUNTIME_SHA256 = '
                + pprint.pformat(binding, sort_dicts=True, width=110) + '\n').encode())
            snapshot_path = ROOT / 'source_snapshot.json'
            snapshot = json.loads(snapshot_path.read_text())
            changed = ARTIFACTS | {'runtime/cupoch_patched/build_provenance.json', 'tools/stop_go/gpu_runtime_binding.py'}
            for rel in changed:
                if rel not in snapshot['source_sha256']:
                    raise ValueError('Artifact was not already bound by the source snapshot: ' + rel)
                snapshot['source_sha256'][rel] = sha(ROOT / rel)
            snapshot['portable_runtime_rebuild'] = {
                'previous_snapshot_sha256': receipt['source_snapshot_sha256'],
                'build_receipt_sha256': sha(receipt_path), 'cuda_arch': receipt['cuda_arch'],
                'numerical_validation_performed': False}
            atomic_bytes(snapshot_path, encode(snapshot))
            manifest_path = ROOT / 'PORTABLE_MANIFEST.json'
            manifest = json.loads(manifest_path.read_text())
            for rel in changed | {'source_snapshot.json'}:
                manifest['files'][rel] = sha(ROOT / rel)
            atomic_bytes(manifest_path, encode(manifest))
            verify(ROOT)
        except BaseException:
            for rel in paths:
                atomic_bytes(ROOT / rel, (backup / rel).read_bytes())
            raise
        print(json.dumps({'status': 'installed', 'backup': str(backup),
            'next': 'Run check_environment.py --backend gpu in Humble/.venv before mapping.',
            'quality': 'Compilation and loading identities are recorded; registration accuracy is not certified.'}))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(str(error))
