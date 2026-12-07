"""Bound, durable prefixes for fresh joint candidate searches.

Recovery always writes a new destination; an interrupted source is read-only.
This is separate from graph-component recovery of a completed candidate audit.
"""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def make_binding(args, nodes, schedule, tasks, labels):
    from joint_registration import _json_safe
    # Execution location may differ, but numerical/resource choices must not.
    ignored = {'output_dir', 'candidate_checkpoint_dir', 'resume_candidate_checkpoint'}
    parameters = {k: v for k, v in vars(args).items() if k not in ignored}
    files = {}
    for name, path in getattr(args, 'session', []):
        path = Path(path).resolve()
        files[str(path)] = _sha(path)
        expected = getattr(args, '_station_manifest_sha256', {}).get(str(path))
        if expected is not None and files[str(path)] != expected:
            raise ValueError('checkpoint: station manifest changed: ' + str(path))
    identities = []
    for node in nodes:
        path = Path(node.cloud).resolve()
        files[str(path)] = _sha(path)
        record = getattr(node, 'visibility_record', {})
        expected = record.get('cloud_sha256')
        if expected is not None and files[str(path)] != expected:
            raise ValueError('checkpoint: station geometry changed: ' + str(path))
        # Raw evidence has already been validated by run_registration before
        # collection. The sidecar hash binds every original frame hash; main
        # verifies consumed raw files again before exporting any solved poses.
        ref = record.get('visibility')
        if ref:
            sidecar = Path(ref['manifest'])
            if not sidecar.is_absolute():
                sidecar = Path(node.manifest_dir) / sidecar
            sidecar = sidecar.resolve()
            files[str(sidecar)] = _sha(sidecar)
            if files[str(sidecar)] != ref['sha256']:
                raise ValueError('checkpoint: visibility binding changed: ' + str(sidecar))
        identities.append(dict(index=node.index, label=labels[node.index], cloud=str(path),
                               capture_segment_id=getattr(node, 'capture_segment_id', None), record=record))
    here = Path(__file__).resolve().parent
    project = here.parent.parent
    sources = {str(p.relative_to(project)): _sha(p)
               for p in project.joinpath('tools').rglob('*') if p.is_file() and p.suffix in {'.py', '.cu', '.so'}
               and 'tests' not in p.parts and '__pycache__' not in p.parts}
    runtime = project / 'runtime'
    sources.update({str(p.relative_to(project)): _sha(p)
                    for p in runtime.rglob('*') if p.is_file() and p.suffix in {'.py', '.so'}
                    and '__pycache__' not in p.parts})
    import numpy, scipy, sys, open3d
    return _json_safe(dict(schema_version=1,
        purpose='exact fresh-schedule prefix, never a completed graph or map',
        parameters=parameters, input_files_sha256=files, station_identities=identities,
        schedule=[dict(target=a.index, source=b.index, kind=kind, task=task)
                  for (a, b, kind, _), task in zip(schedule, tasks, strict=True)],
        source_sha256=sources,
        environment=dict(python=sys.version, executable=sys.executable,
                         numpy=numpy.__version__, scipy=scipy.__version__, open3d=open3d.__version__,
                         open3d_max_threads=(int(open3d.utility.get_max_threads())
                             if callable(getattr(open3d.utility, 'get_max_threads', None)) else None),
                         thread_environment={name: os.environ.get(name) for name in
                             ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})))


def _row(schedule, labels, index, metrics):
    target, source, kind, _ = schedule[index]
    return dict(target=target.index, source=source.index, kind=kind,
                target_label=labels[target.index], source_label=labels[source.index], metrics=metrics)


def _validate_row(row, schedule, tasks, labels, index):
    if not isinstance(row, dict) or type(row.get('target')) is not int or type(row.get('source')) is not int:
        raise ValueError('checkpoint pair indices must be integers')
    metrics = row.get('metrics')
    if not isinstance(metrics, dict) or type(metrics.get('pair_random_seed')) is not int:
        raise ValueError('checkpoint pair metrics require an integer seed')
    if type(tasks[index]['seed']) is not int or metrics['pair_random_seed'] != tasks[index]['seed']:
        raise ValueError('checkpoint pair seed differs from scheduled task')
    expected = _row(schedule, labels, index, metrics)
    if set(row) != set(expected) or any(row[key] != expected[key] for key in expected if key != 'metrics'):
        raise ValueError('checkpoint pair identity differs from schedule')


def collect_checkpointed(reg, cache, args, nodes, schedule, tasks, labels, state, collector):
    from candidate_journal import CandidateJournal
    output = getattr(args, 'output_dir', None)
    destination = getattr(args, 'candidate_checkpoint_dir', None)
    resume = getattr(args, 'resume_candidate_checkpoint', None)
    if destination is None and output is not None:
        destination = Path(output) / 'candidate_checkpoint'
    if destination is None:
        if resume:
            raise ValueError('checkpoint recovery requires a new output directory')
        completed = 0
        with closing(collector(reg, cache, args, tasks)) as results:
            for index, metrics in enumerate(results):
                if index >= len(tasks):
                    raise ValueError('candidate collector returned excess results')
                completed += 1
                yield _row(schedule, labels, index, metrics)
        if completed != len(tasks):
            raise ValueError('candidate collector returned an incomplete sequence')
        return
    destination = Path(destination).resolve()
    if resume and Path(resume).resolve() == destination:
        raise ValueError('checkpoint recovery must write a NEW destination')
    binding = make_binding(args, nodes, schedule, tasks, labels)
    selection = state['joint_selection']
    selection.update(candidate_checkpoint=str(destination), checkpointed_pairs=0, cached_pairs=0)
    with CandidateJournal(destination, binding) as journal:
        selection['checkpoint_binding_sha256'] = journal.binding_sha256
        prefix = 0
        if resume:
            with CandidateJournal(resume, binding, resume=True, read_only=True) as previous:
                if len(previous) > len(tasks):
                    raise ValueError('checkpoint prefix exceeds current schedule')
                selection['checkpoint_source'] = str(Path(resume).resolve())
                selection['checkpoint_source_recovery'] = previous.recovery
                for index, cached in previous.iter_cached():
                    _validate_row(cached, schedule, tasks, labels, index)
                    # The journal codec restores the original array dtype,
                    # tuples and IEEE float bits; do not coerce cached metrics.
                    row = cached
                    journal.append(index, row)
                    prefix += 1
                    selection.update(checkpointed_pairs=prefix, cached_pairs=prefix)
                    yield row
        print(f'candidate checkpoint: restored={prefix}/{len(tasks)}; destination={destination}', flush=True)
        completed = prefix
        with closing(collector(reg, cache, args, tasks[prefix:])) as results:
            for index, metrics in enumerate(results, prefix):
                if index >= len(tasks):
                    raise ValueError('candidate collector returned excess results')
                row = _row(schedule, labels, index, metrics)
                _validate_row(row, schedule, tasks, labels, index)
                # A progress line cannot claim completion before the result is
                # durably written. Crash recovery never trusts an in-memory row.
                journal.append(index, row)
                completed += 1
                selection['checkpointed_pairs'] = completed
                yield row
        if completed != len(tasks):
            raise ValueError('candidate collector returned an incomplete sequence')
        selection['checkpoint_complete'] = True
