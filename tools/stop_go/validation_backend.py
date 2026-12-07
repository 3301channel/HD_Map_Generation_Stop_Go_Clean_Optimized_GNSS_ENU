"""Lazy validation backend selection. The default CPU path imports no CUDA code."""
import os
from threading import RLock


class ValidationBackendError(RuntimeError):
    """Fatal backend/configuration failure, never a rejected geometric match."""


_lock = RLock()
_runtime = None
_runtime_key = None


def selected_backend(args):
    """The public cpu/gpu master switch overrides the internal test switch."""
    master = getattr(args, 'backend', None)
    if master is not None:
        if master not in ('cpu', 'gpu'):
            raise ValidationBackendError('backend must be cpu or gpu')
        return 'cuda-f64' if master == 'gpu' else 'cpu'
    selected = getattr(args, 'validation_backend', 'cpu')
    if selected not in ('cpu', 'cuda-f64'):
        raise ValidationBackendError('validation_backend must be cpu or cuda-f64')
    return selected


def get_backend(args):
    """Return None for CPU or one process-local, bounded, locked GPU runtime.

    Missing legacy arguments retain the original CPU behavior. CUDA errors are
    explicit; this selector never falls back to CPU after a requested GPU mode.
    """
    if selected_backend(args) == 'cpu':
        return None
    maximum = getattr(args, 'gpu_cache_targets', 4)
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise ValidationBackendError('gpu_cache_targets must be a positive integer')
    global _runtime, _runtime_key
    key = (os.getpid(), maximum)
    with _lock:
        if _runtime is None or _runtime_key != key:
            try:
                from gpu_validation import GPUValidationRuntime
                runtime = GPUValidationRuntime(maximum_targets=maximum)
            except ValidationBackendError:
                raise
            except Exception as error:
                raise ValidationBackendError(f'Cannot initialize cuda-f64 validation: {error}') from error
            _runtime, _runtime_key = runtime, key
        return _runtime
