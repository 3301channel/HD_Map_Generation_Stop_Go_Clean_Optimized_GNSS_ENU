"""Honor an explicit one-thread policy across OpenMP and newer Open3D TBB.

Open3D 0.20 uses TBB for legacy CPU registration. OMP_NUM_THREADS and BLAS
environment settings alone do not limit that runtime. The caller supplies its
already imported Open3D module; importing this helper has no runtime side effects.
"""
from __future__ import annotations

import os


def configure_registration_threads(open3d_module, limit=None):
    """Apply an explicit Open3D CPU limit and return JSON-safe policy evidence.

    Without ``limit``, only OMP_NUM_THREADS=1 opts into this policy. Other caller
    configurations are preserved. Older Open3D releases have no TBB control API
    and continue to rely on their existing pre-import OpenMP environment limits.
    This changes only the current process; proposal workers call it separately.
    """
    if limit is None:
        limit = 1 if os.environ.get('OMP_NUM_THREADS') == '1' else None
        source = 'OMP_NUM_THREADS' if limit is not None else 'unchanged'
    else:
        source = 'explicit'
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError('registration thread limit must be a positive integer')
    utility = open3d_module.utility
    setter = getattr(utility, 'set_max_threads', None)
    getter = getattr(utility, 'get_max_threads', None)
    applied = limit is not None and callable(setter)
    if applied:
        setter(limit)
    effective = int(getter()) if callable(getter) else None
    if applied and effective is not None and not 1 <= effective <= limit:
        raise RuntimeError('Open3D did not apply the requested CPU thread limit')
    return {'requested_threads': limit, 'source': source,
            'open3d_version': str(getattr(open3d_module, '__version__', 'unknown')),
            'open3d_thread_control_available': callable(setter),
            'open3d_max_threads': effective, 'applied': applied}
