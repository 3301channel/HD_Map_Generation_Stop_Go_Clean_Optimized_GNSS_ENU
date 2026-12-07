"""Explicit Float64 CUDA validation, with counted CPU repairs of ambiguity.

No normal/feature/global-registration/GICP algorithm is implemented here.
GPU errors are fatal ValidationBackendError, never CPU fallback or bad matches.
"""
from collections import OrderedDict
from functools import wraps
import hashlib
import os
from pathlib import Path
from threading import RLock
import weakref

import numpy as np
from scipy.spatial import cKDTree

from validation_backend import ValidationBackendError


def _locked(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            try:
                return method(self, *args, **kwargs)
            except ValidationBackendError:
                raise
            except Exception as error:
                self._stats['backend_errors'] += 1
                raise ValidationBackendError(f'cuda-f64 {method.__name__} failed: {error}; no automatic CPU fallback') from error
    return call


def _xyz(value, label):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError(f'{label} must be finite (N,3) Float64 coordinates')
    return array


def _snapshot(value):
    result = np.array(value, dtype=np.float64, order='C', copy=True)
    result.setflags(write=False)
    return result


class GPUValidationRuntime:
    def __init__(self, maximum_targets=4):
        self._lock = RLock()
        self.maximum_targets = maximum_targets
        self._entries = OrderedDict()
        self._ray_groups = weakref.WeakKeyDictionary()
        self._query = None
        self._stats = {name: 0 for name in (
            'target_group_builds', 'target_group_hits', 'target_group_evictions',
            'geometry_index_builds', 'ray_index_builds', 'query_uploads', 'query_cache_hits',
            'nearest_calls', 'nearest_points', 'nearest_cpu_repair_calls', 'nearest_cpu_repaired_rows',
            'nearest_tie_rows', 'nearest_radius_boundary_rows', 'nearest_missing_rows',
            'ray_frame_calls', 'ray_points', 'ray_cpu_repair_calls', 'ray_cpu_repaired_rows',
            'ray_cutoff_tie_rows', 'ray_radius_boundary_rows', 'ray_radial_boundary_rows',
            'ray_enclosure_boundary_rows', 'attached_temporal_evidence', 'backend_errors')}
        import open3d as o3d
        from gpu_neighbors import GPUHybridIndex, tensor
        from ray_kernel import RayKernel
        if not o3d._build_config.get('BUILD_CUDA_MODULE', False) or not o3d.core.cuda.is_available():
            raise ValidationBackendError('cuda-f64 requested but this Open3D/CUDA device is unavailable')
        self.o3d, self._index_class, self._tensor = o3d, GPUHybridIndex, tensor
        self.device = o3d.core.Device('CUDA:0')
        o3d.core.cuda.synchronize(self.device)
        self._kernel = RayKernel()
        folder = Path(__file__).resolve().parent
        self._hashes = {name: hashlib.sha256((folder/name).read_bytes()).hexdigest()
                       for name in ('gpu_validation.py', 'gpu_neighbors.py', 'ray_kernel.py',
                                    'ray_cuda.cu', 'libray_cuda.so')}

    def _entry(self, key, owner, kind):
        entry = self._entries.get(key)
        if entry is None:
            entry = {'owner': owner, 'kind': kind}
            if kind == 'rays':
                entry['frames'] = {}
            self._entries[key] = entry
            self._stats['target_group_builds'] += 1
            while len(self._entries) > self.maximum_targets:
                self._entries.popitem(last=False)
                self._stats['target_group_evictions'] += 1
        else:
            self._stats['target_group_hits'] += 1
        self._entries.move_to_end(key)
        return entry

    def _geometry(self, target, radius):
        key = ('geometry', int(target.__array_interface__['data'][0]), target.shape,
               target.strides, float(radius))
        entry = self._entry(key, target, 'geometry')
        if 'snapshot' not in entry or not np.array_equal(entry['snapshot'], target):
            snapshot = _snapshot(target)
            entry.update(snapshot=snapshot, index=self._index_class(snapshot, radius),
                         cpu_tree=cKDTree(snapshot))
            self._stats['geometry_index_builds'] += 1
        return entry

    def _ray(self, evidence):
        parent_ref = self._ray_groups.get(evidence)
        parent = parent_ref() if parent_ref is not None else None
        owner = parent if parent is not None else evidence
        entry = self._entry(('rays', id(owner)), owner, 'rays')
        if parent is not None:
            active_frames = {id(ray) for ray in parent._rays}
            for old_key in set(entry['frames']) - active_frames:
                del entry['frames'][old_key]
        directions = _xyz(evidence.directions, 'target directions')
        ranges = np.asarray(evidence.ranges, dtype=np.float64)
        if ranges.shape != (len(directions),) or not np.isfinite(ranges).all():
            raise ValueError('target ranges must be finite and match target directions')
        frame = entry['frames'].get(id(evidence))
        if (frame is None or frame['radius'] != evidence.radius or
                not np.array_equal(frame['directions'], directions) or
                not np.array_equal(frame['ranges'], ranges)):
            dirs, hits = _snapshot(directions), _snapshot(ranges)
            gpu_dirs, gpu_ranges = self._tensor(dirs), self._tensor(hits)
            frame = {'owner': evidence, 'radius': evidence.radius, 'directions': dirs, 'ranges': hits,
                     'gpu_directions': gpu_dirs, 'gpu_ranges': gpu_ranges,
                     'index': self._index_class(gpu_dirs, evidence.radius),
                     'maximum_range': float(np.max(np.abs(hits))) if len(hits) else 0.}
            entry['frames'][id(evidence)] = frame
            self._stats['ray_index_builds'] += 1
        return frame

    def _ray_query(self, q):
        entry = self._query
        if entry is None or not np.array_equal(entry['snapshot'], q):
            snapshot = _snapshot(q)
            # Preserve exactly the original CPU query normalization and source
            # transform. The expensive NN and angular-mask kernel run on CUDA.
            ranges = np.linalg.norm(snapshot, axis=1)
            if not np.isfinite(ranges).all() or np.any(ranges <= 1e-6):
                raise ValueError('ray query must already pass original finite/range filtering')
            directions = snapshot / ranges[:, None]
            entry = {'snapshot': snapshot, 'gpu_points': self._tensor(snapshot),
                     'gpu_directions': self._tensor(directions), 'ranges': ranges}
            self._query = entry
            self._stats['query_uploads'] += 1
        else:
            self._stats['query_cache_hits'] += 1
        return entry

    @_locked
    def nearest(self, target_xyz, query_xyz, radius):
        """Return original-gate nearest distances and indices (missing inf/0).

        Search k=2, then resolve near ties/radius-boundary rows with the exact
        original unbounded cKDTree k=1 query. These repairs are always counted.
        """
        target, query = _xyz(target_xyz, 'target'), _xyz(query_xyz, 'query')
        radius = float(radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('nearest radius must be finite and positive')
        self._stats['nearest_calls'] += 1
        self._stats['nearest_points'] += len(query)
        if not len(query) or not len(target):
            return np.full(len(query), np.inf), np.zeros(len(query), dtype=np.int64)
        entry = self._geometry(target, radius)
        ids_gpu, d2_gpu, counts_gpu = entry['index'].query_device(query, 2)
        self.o3d.core.cuda.synchronize(self.device)
        ids = ids_gpu.cpu().numpy().copy()
        d2 = d2_gpu.cpu().numpy().copy()
        counts = counts_gpu.cpu().numpy().copy().reshape(-1)
        if np.any((counts < 0) | (counts > 2)):
            raise ValueError('CUDA nearest returned invalid neighbor counts')
        available = np.arange(2)[None, :] < counts[:, None]
        available &= (ids >= 0) & (ids < len(target)) & np.isfinite(d2)
        distances = np.where(available, np.sqrt(np.maximum(d2, 0.)), np.inf)
        nearest, selected = distances[:, 0].copy(), ids[:, 0].astype(np.int64, copy=True)
        both = available.all(axis=1)
        ties = np.zeros(len(query), dtype=bool)
        ties[both] = (np.abs(distances[both, 1]-distances[both, 0]) <=
                      128*np.finfo(float).eps*np.maximum(1., np.maximum(distances[both, 0], distances[both, 1])))
        boundary = available[:, 0] & (np.abs(nearest-radius) <= 128*np.finfo(float).eps*max(1., radius))
        repair = ties | boundary
        if repair.any():
            nearest[repair], selected[repair] = entry['cpu_tree'].query(query[repair], workers=1)
            self._stats['nearest_cpu_repair_calls'] += 1
            self._stats['nearest_cpu_repaired_rows'] += int(repair.sum())
        self._stats['nearest_tie_rows'] += int(ties.sum())
        self._stats['nearest_radius_boundary_rows'] += int(boundary.sum())
        missing = ~np.isfinite(nearest) | (nearest > radius)
        nearest[missing], selected[missing] = np.inf, 0
        self._stats['nearest_missing_rows'] += int(missing.sum())
        return nearest, selected

    @_locked
    def frame_masks(self, evidence, q):
        """Same masks/excess contract as visibility_evidence._frame_masks."""
        q = _xyz(q, 'ray query')
        count = len(q)
        self._stats['ray_frame_calls'] += 1
        self._stats['ray_points'] += count
        if evidence.tree is None or evidence.radius <= 0 or not count:
            return np.zeros(count, bool), np.zeros(count, bool), np.zeros(count, float)
        if evidence.neighbors != 12:
            raise ValueError('CUDA ray kernel requires exactly 12 neighbors')
        frame, query = self._ray(evidence), self._ray_query(q)
        ids, d2, counts = frame['index'].query_device(query['gpu_directions'], 13)
        support_gpu, conflict_gpu, excess_gpu, enclosure_gpu = self._kernel.launch(
            query['gpu_points'], frame['gpu_directions'], frame['gpu_ranges'],
            ids[:, :12].contiguous(), d2[:, :12].contiguous(), counts,
            evidence.radius, evidence.radial_margin, return_guard=True)
        support = support_gpu.cpu().numpy().astype(bool)
        conflict = conflict_gpu.cpu().numpy().astype(bool)
        excess = excess_gpu.cpu().numpy().copy()
        enclosure = enclosure_gpu.cpu().numpy().astype(bool)
        distances2 = d2.cpu().numpy().copy()
        neighbors = counts.cpu().numpy().copy().reshape(-1)
        if np.any((neighbors < 0) | (neighbors > 13)):
            raise ValueError('CUDA ray search returned invalid neighbor counts')
        have12, have13 = neighbors >= 12, neighbors >= 13
        radius2 = float(evidence.radius)*float(evidence.radius)
        tolerance = 128*np.finfo(float).eps*max(1., radius2)
        ties = have13 & (np.abs(distances2[:, 11]-distances2[:, 12]) <= tolerance)
        boundary = have12 & (np.abs(distances2[:, 11]-radius2) <= tolerance)
        eligible = have12 & (np.sqrt(np.maximum(distances2[:, 11], 0.)) <= evidence.radius)
        scale = np.maximum(np.maximum(1., query['ranges']), max(frame['maximum_range'], abs(evidence.radial_margin)))
        radial = eligible & (np.abs(excess) <= 128*np.finfo(float).eps*scale)
        repair = ties | boundary | radial | enclosure
        if repair.any():
            from visibility_evidence import _frame_masks
            corrected = _frame_masks(evidence, q[repair])
            support[repair], conflict[repair], excess[repair] = corrected
            self._stats['ray_cpu_repair_calls'] += 1
            self._stats['ray_cpu_repaired_rows'] += int(repair.sum())
        self._stats['ray_cutoff_tie_rows'] += int(ties.sum())
        self._stats['ray_radius_boundary_rows'] += int(boundary.sum())
        self._stats['ray_radial_boundary_rows'] += int(radial.sum())
        self._stats['ray_enclosure_boundary_rows'] += int(enclosure.sum())
        if not np.isfinite(excess).all():
            raise ValueError('nonfinite CUDA ray excess')
        return support, conflict, excess

    @_locked
    def attach(self, evidence):
        if not hasattr(evidence, 'set_mask_provider') or not hasattr(evidence, '_rays'):
            raise ValueError('GPU temporal validation requires TemporalRayEvidence with verified raw frames')
        parent = weakref.ref(evidence)
        for ray in evidence._rays:
            self._ray_groups[ray] = parent
        evidence.set_mask_provider(self)
        self._stats['attached_temporal_evidence'] += 1
        return evidence

    @_locked
    def describe(self):
        gpu_indices = sum(1 if entry['kind'] == 'geometry' else len(entry['frames'])
                          for entry in self._entries.values())
        return {'backend': 'cuda-f64', 'device': 'CUDA:0', 'pid': os.getpid(),
                'open3d_version': self.o3d.__version__, 'arithmetic_dtype': 'Float64',
                'maximum_cached_target_groups': self.maximum_targets,
                'cached_target_groups': len(self._entries), 'cached_gpu_indices': gpu_indices,
                'cache_unit': 'one geometry target or one temporal target with its raw frames',
                'query_cache_entries': int(self._query is not None),
                'serialized_by_process_rlock': True,
                'source_transforms_and_query_normalization': 'unchanged CPU Float64',
                'cpu_ambiguity_repairs': 'explicit original CPU queries/masks for near ties and decision boundaries',
                'automatic_cpu_fallback': False, 'stats': dict(self._stats),
                'runtime_sha256': dict(self._hashes)}
