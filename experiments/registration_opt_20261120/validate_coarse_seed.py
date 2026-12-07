#!/usr/bin/env python3
"""Limited CPU-only coarse proposal repeatability check; no GICP or map build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / 'project'
SOURCE_REPORT = Path('/home/cnne/codex/parallel_import_20261120/registration_cpu16_gpu1_v1/throughput_report.json')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, report):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def compare(reference, actual):
    import numpy as np
    left, right = reference['candidates'], actual['candidates']
    methods = []
    for index, (a, b) in enumerate(zip(left, right)):
        methods.append({'index': index, 'hypothesis': a['hypothesis'],
                        'exact': a == b,
                        'maximum_matrix_abs_difference': float(np.max(np.abs(
                            np.asarray(a['transform']) - np.asarray(b['transform']))))})
    return {'full_payload_exact': reference == actual,
            'candidate_count': [len(left), len(right)], 'candidates': methods,
            'input_digests_exact': all(reference[k] == actual[k] for k in ('target_digest', 'source_digest')),
            'generation_errors_exact': reference['generation_errors'] == actual['generation_errors']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fresh-process', action='store_true')
    args_cli = parser.parse_args()
    output = args_cli.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or any(os.environ.get(k) != '1'
            for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')):
        raise RuntimeError('Requires hidden CUDA devices and one thread per CPU library')
    if os.getpriority(os.PRIO_PROCESS, 0) < 19:
        raise RuntimeError('Requires nice 19')
    sys.path.insert(0, str(PROJECT / 'tools' / 'stop_go'))
    import register_stations as reg
    if Path(reg.__file__).resolve() != PROJECT / 'tools/stop_go/register_stations.py':
        raise RuntimeError('wrong registration module')
    def forbidden(*args, **kwargs):
        raise AssertionError('GPU/full fine preprocessing/refinement is forbidden in this check')
    reg.get_backend = reg.get_mapping_backend = reg.refine = forbidden
    reg.CloudCache.configure_validation = reg.CloudCache.get = forbidden
    source = json.loads(SOURCE_REPORT.read_text())
    indices = [5, 10]
    tasks = [(index, source['tasks'][index]) for index in indices]
    options = dict(source['parameters']['effective_parameters'])
    options.update(backend='cpu', validation_backend='cpu', registration_workers=1, coarse_workers=0)
    args = SimpleNamespace(**options)
    inputs = {path: digest(path) for _, task in tasks for path in (task['target'], task['source'])}
    if any(value != source['input_sha256'][path] for path, value in inputs.items()):
        raise RuntimeError('PCD differs from saved throughput inputs')
    sources = {str(Path(module.__file__).resolve()): digest(module.__file__)
               for module in list(sys.modules.values()) if getattr(module, '__file__', None)
               and Path(module.__file__).suffix == '.py'
               and Path(module.__file__).resolve().is_relative_to(PROJECT)}
    sources[str(Path(__file__).resolve())] = digest(__file__)
    report = dict(status='running', cpu_only=True, fine_registration_run=False,
        official_project_modified=False, seed_scheme=reg.CANDIDATE_SEED_SCHEME,
        fresh_process=args_cli.fresh_process, source_report=str(SOURCE_REPORT),
        source_report_sha256=digest(SOURCE_REPORT), input_sha256=inputs, source_sha256=sources,
        parameters=options, trials=[], pid=os.getpid(), nice=os.getpriority(os.PRIO_PROCESS, 0),
        limits='Two pairs, one thread, tested repetitions only; no general determinism or registration-quality claim.')
    save(output, report)
    passed = True
    for index, task in tasks:
        cache = reg.CloudCache(args.coarse_voxel, args.fine_voxel, 2)
        baseline = None
        modes = ['new_process_cold'] if args_cli.fresh_process else ['cold', 'warm', 'rebuilt_cache']
        for mode in modes:
            if mode == 'rebuilt_cache':
                cache = reg.CloudCache(args.coarse_voxel, args.fine_voxel, 2)
            start = time.perf_counter()
            payload = reg.prepare_pair_candidates(cache, task['target'], task['source'], args,
                                                  include_global=True, pair_seed=task['seed'])
            elapsed = time.perf_counter() - start
            baseline = payload if baseline is None else baseline
            comparison = compare(baseline, payload)
            passed &= comparison['full_payload_exact']
            report['trials'].append(dict(pair_index=index, task=task, mode=mode,
                elapsed_s=elapsed, payload=payload, comparison_to_cold=comparison))
            save(output, report)
            print(f"pair={index} mode={mode} candidates={len(payload['candidates'])} exact={comparison['full_payload_exact']} seconds={elapsed:.3f}", flush=True)
    if not args_cli.fresh_process:
        child_output = output.with_name(output.stem + '_fresh_process.json')
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--output', str(child_output), '--fresh-process']
        child = subprocess.run(command, check=False)
        child_report = json.loads(child_output.read_text())
        cross = []
        for index in indices:
            before = next(t for t in report['trials'] if t['pair_index'] == index and t['mode'] == 'cold')
            after = next(t for t in child_report['trials'] if t['pair_index'] == index)
            comparison = compare(before['payload'], after['payload'])
            cross.append(dict(pair_index=index, comparison=comparison))
            passed &= comparison['full_payload_exact']
            print(f"pair={index} new_process_exact={comparison['full_payload_exact']}", flush=True)
        report.update(fresh_process_report=str(child_output), fresh_process_sha256=digest(child_output),
                      fresh_process_comparisons=cross)
        passed &= child.returncode == 0 and child_report['passed']
    report['source_hashes_unchanged'] = all(digest(path) == value for path, value in sources.items())
    report['input_hashes_unchanged'] = all(digest(path) == value for path, value in inputs.items())
    report['cupoch_loaded'] = any(name == 'cupoch' or name.startswith('cupoch.') for name in sys.modules)
    passed &= report['source_hashes_unchanged'] and report['input_hashes_unchanged'] and not report['cupoch_loaded']
    report.update(status='complete', passed=bool(passed))
    save(output, report)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
