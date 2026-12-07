#!/usr/bin/env python3
"""Verify the source delivery and active code bindings without loading mapping libraries."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(root=ROOT):
    manifest = json.loads((root / 'PORTABLE_MANIFEST.json').read_text())
    snapshot = json.loads((root / 'source_snapshot.json').read_text())
    failures = []
    for label, files in (('bundle', manifest['files']), ('code', snapshot['source_sha256'])):
        for rel, expected in files.items():
            path = root / rel
            if Path(rel).is_absolute() or '..' in Path(rel).parts or not path.resolve().is_relative_to(root.resolve()):
                failures.append(f'{label}: invalid path {rel}')
            elif path.is_symlink() or not path.is_file() or sha(path) != expected:
                failures.append(f'{label}: missing or changed {rel}')
    if failures:
        raise ValueError('\n'.join(failures[:30]))
    return {'status': 'verified', 'bundle_files': len(manifest['files']),
            'code_files': len(snapshot['source_sha256']), 'mutable': manifest.get('mutable', [])}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        print(json.dumps(verify(), ensure_ascii=False))
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(str(e))


if __name__ == '__main__':
    main()
