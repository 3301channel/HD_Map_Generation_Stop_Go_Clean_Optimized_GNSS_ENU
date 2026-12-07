"""Opt-in bounded CPU proposal workers feeding one ordered refinement consumer.

No point clouds, normals or FPFH arrays cross IPC. Cancellation terminates only
this iterator's workers. The disabled default does not create subprocesses.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import copy
import importlib
import multiprocessing as mp
from multiprocessing.connection import wait as wait_sentinels
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


class CoarsePreparationError(RuntimeError):
    pass


_WORKER = None
_WORKER_ERROR = None
_THREAD_LIMIT = None
_ENVIRONMENT = {'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1',
                'MKL_NUM_THREADS':'1', 'NUMEXPR_NUM_THREADS':'1',
                'CUDA_VISIBLE_DEVICES':''}


@contextmanager
def _spawn_environment():
    # Spawn imports the parent's entry module before the initializer. Mask CUDA
    # in the child's inherited environment before that import, then restore the
    # parent's environment before yielding control to its GPU consumer.
    previous = {key: os.environ.get(key) for key in _ENVIRONMENT}
    os.environ.update(_ENVIRONMENT)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value


def _limit_child_resources():
    os.environ.update(_ENVIRONMENT)
    try: os.nice(5)
    except (AttributeError, OSError): pass


def _options(args, workers):
    keys = ('coarse_voxel', 'fine_voxel', 'coarse_max_correspondence',
            'global_search', 'height_yaw_candidates', 'random_seed')
    options = {key:getattr(args, key) for key in keys if hasattr(args, key)}
    options.update(backend='cpu', validation_backend='cpu', registration_workers=1,
                   coarse_workers=0, cache_size=max(2, min(4, int(getattr(args, 'cache_size', 12)) // max(workers, 1))))
    return options


def _new_context(options):
    reg = importlib.import_module('register_stations')
    if Path(reg.__file__).resolve().parent != Path(__file__).resolve().parent:
        raise CoarsePreparationError('worker imported registration code from another project')
    args = SimpleNamespace(**options)
    # Never call configure_validation/get_backend in a proposal worker.
    cache = reg.CloudCache(args.coarse_voxel, args.fine_voxel, args.cache_size)
    return reg, args, cache


def _initialize_worker(options):
    global _WORKER, _WORKER_ERROR, _THREAD_LIMIT
    _limit_child_resources()
    try:
        _WORKER = _new_context(options)
        from registration_threads import configure_registration_threads
        # Open3D >= 0.20 uses TBB; OpenMP/BLAS environment limits alone do
        # not bound it. Apply its process-local control before any cloud work.
        configure_registration_threads(_WORKER[0].o3d, limit=1)
        try:
            from threadpoolctl import threadpool_limits
            _THREAD_LIMIT = threadpool_limits(limits=1)
        except ImportError:
            pass  # Environment limits already applied before worker imports.
        _WORKER_ERROR = None
    except Exception as error:
        # Returning an explicit per-task failure avoids initializer respawn or
        # loss of the pair identity in a process-pool initialization failure.
        _WORKER_ERROR = f'{type(error).__name__}: {error}'


def _prepare(context, task):
    reg, args, cache = context
    pair_args = copy.copy(args)
    if 'height_yaw_candidates' in task:
        pair_args.height_yaw_candidates = task['height_yaw_candidates']
    return reg.prepare_pair_candidates(cache, Path(task['target']), Path(task['source']),
        pair_args, include_global=True, pair_seed=task['seed'])


def _prepare_worker(task):
    if _WORKER_ERROR is not None:
        raise CoarsePreparationError(_WORKER_ERROR)
    if _WORKER is None:
        raise CoarsePreparationError('coarse worker was not initialized')
    return _prepare(_WORKER, task)


def _wait_for_worker_exit(processes, timeout):
    """Wait for OS exit signals without competing with the pool's waitpid."""
    remaining = {process.sentinel: process for process in processes}
    deadline = time.monotonic() + timeout
    while remaining:
        ready = wait_sentinels(list(remaining), timeout=max(0., deadline - time.monotonic()))
        if not ready:
            break
        for sentinel in ready:
            remaining.pop(sentinel)
    return list(remaining.values())


def _shutdown(executor, pending, failed):
    for _, future in pending:
        future.cancel()
    # Python 3.10 lacks Executor.terminate_workers(). Capture only processes
    # owned by this pool before shutdown clears its private process registry.
    processes = list((getattr(executor, '_processes', None) or {}).values())
    if failed:
        manager = getattr(executor, '_executor_manager_thread', None)
        results = getattr(executor, '_result_queue', None)
        executor.shutdown(wait=False, cancel_futures=True)
        # ProcessPool's manager owns Process.join/poll and waitpid. Calling any
        # of those here concurrently can reap a child before the manager sets
        # its returncode, leaving is_alive() spuriously true. Sentinels only
        # observe exit; the manager remains the sole owner of child reaping.
        for process in _wait_for_worker_exit(processes, 0.):
            process.terminate()
        remaining = _wait_for_worker_exit(processes, 2.)
        for process in remaining:
            process.kill()
        remaining = _wait_for_worker_exit(remaining, 2.)
        if manager is not None:
            manager.join(timeout=2.)
        manager_alive = manager is not None and manager.is_alive()
        if results is not None and not manager_alive:
            results.close()
        if remaining or manager_alive:
            raise CoarsePreparationError('coarse pool shutdown incomplete: '
                f'worker_pids={[process.pid for process in remaining]}, manager_alive={manager_alive}')
    else:
        executor.shutdown(wait=True, cancel_futures=True)


def _ordered_spawn(tasks, function, *, workers, max_pending, initializer=None, initargs=()):
    """Yield in order with at most max_pending jobs ahead of the consumer.

    The payload handed to the consumer is separate from this queue bound.
    Refill before yielding so CPU preparation runs during consumer refinement,
    including when workers=max_pending=1.
    """
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                   initializer=initializer, initargs=initargs)
    pending = deque(); source = iter(tasks); exhausted = False; complete = False
    def fill():
        nonlocal exhausted
        while len(pending) < max_pending and not exhausted:
            try: task = next(source)
            except StopIteration:
                exhausted = True; break
            with _spawn_environment():
                pending.append((task, executor.submit(function, task)))
    try:
        fill()
        while pending:
            task, future = pending.popleft()
            try: payload = future.result()
            except Exception as error:
                identity = f'{task.get("target", "?")} <- {task.get("source", "?")}'
                raise CoarsePreparationError(f'coarse preparation failed for {identity}: {error}') from error
            refill_error = None
            try:
                fill()
            except Exception as error:
                # A look-ahead/input failure must not suppress an already
                # completed ordered result. Surface it on the next pull, as
                # the previous refill-after-yield implementation did.
                refill_error = error
            yield task, payload
            if refill_error is not None:
                raise refill_error
        complete = True
    finally:
        primary_error = sys.exc_info()[1]
        try:
            _shutdown(executor, pending, failed=not complete)
        except Exception as cleanup_error:
            if primary_error is None or isinstance(primary_error, GeneratorExit):
                raise
            # Retain the original pair identity/cause when cleanup also fails.
            primary_error.coarse_cleanup_error = str(cleanup_error)
            note = f'coarse cleanup also failed: {cleanup_error}'
            if hasattr(primary_error, 'add_note'):
                primary_error.add_note(note)
            else:  # Python 3.10: keep all original args and expose cleanup.
                primary_error.args = (*primary_error.args, note)


def iter_prepared_candidates(args, tasks, *, workers=0, max_pending=None):
    """Yield (original task, small prepared payload) in exact input order.

    workers=0 is an explicit CPU-only serial path. The mapping integration opts
    in only for a GPU parent with one refinement worker; typical workers=2.
    Errors stop the pipeline with pair identity; no failed candidate is dropped.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError('coarse workers must be a nonnegative integer')
    if workers == 0:
        context = _new_context(_options(args, 1))
        for task in tasks:
            try: payload = _prepare(context, task)
            except Exception as error:
                raise CoarsePreparationError(f'coarse preparation failed for {task.get("target")} <- {task.get("source")}: {error}') from error
            yield task, payload
        return
    bound = 2 * workers if max_pending is None else max_pending
    if isinstance(bound, bool) or not isinstance(bound, int) or not 1 <= bound <= max(2, 4 * workers):
        raise ValueError('max_pending must be an integer between 1 and four times coarse workers')
    yield from _ordered_spawn(tasks, _prepare_worker, workers=workers, max_pending=bound,
        initializer=_initialize_worker, initargs=(_options(args, workers),))
