"""Explicit CPU/GPU mapping dispatch. CPU import never initializes CUDA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import threading

from validation_backend import ValidationBackendError

_instances = {}


def get_mapping_backend(args):
    name = getattr(args, 'backend', 'cpu')
    if name == 'cpu':
        return None
    if name != 'gpu':
        raise ValueError('backend must be cpu or gpu')
    if int(getattr(args, 'registration_workers', 1)) != 1:
        raise ValueError('GPU backend requires registration_workers=1')
    capacity = int(getattr(args, 'gpu_cache_targets', 4))
    if capacity < 1:
        raise ValueError('gpu_cache_targets must be positive')
    key = (os.getpid(), capacity)
    if key not in _instances:
        _instances[key] = GPUMapBackend(capacity)
    return _instances[key]


class GPUMapBackend:
    def __init__(self, capacity):
        try:
            from gpu_gicp import PatchedGICP
            from strict_normal_kernel import StrictNormalKernel
            self.gicp = PatchedGICP(maximum_clouds=2*capacity)
            self.normal_kernel = StrictNormalKernel()
        except Exception as error:
            raise ValidationBackendError(f'GPU mapping initialization failed: {error}') from error
        self.lock = threading.RLock()
        self.normal_calls = 0
        self.normal_points = 0
        self.normal_cpu_tie_rows = 0
        self.normal_records = {}
        self.capacity = capacity

    def fine_normals(self, cloud, voxel):
        import numpy as np
        import open3d as o3d
        from strict_gpu_normals import run_strict_normals
        try:
            with self.lock:
                points = np.asarray(cloud.points)
                if not len(points):
                    cloud.normals = o3d.utility.Vector3dVector(np.empty((0, 3)))
                    return
                result = run_strict_normals(points, max(2.5*voxel, .4), max_nn=50,
                                            output_dtype='float64', collect_diagnostics=True)
                cloud.normals = o3d.utility.Vector3dVector(result['normals'])
                self.normal_calls += 1
                self.normal_points += len(points)
                self.normal_cpu_tie_rows += result['explicit_cpu_tie_rows']
                digest = hashlib.sha256(points.tobytes()).hexdigest()
                self.normal_records[digest] = dict(points=len(points),
                    counts_sha256=hashlib.sha256(result['counts'].tobytes()).hexdigest(),
                    sorted_indices_sha256=hashlib.sha256(np.sort(result['indices'],axis=1).tobytes()).hexdigest(),
                    normal_valid_sha256=hashlib.sha256(result['normal_valid'].tobytes()).hexdigest(),
                    valid_points=int(result['normal_valid'].sum()),
                    cpu_tie_rows=result['explicit_cpu_tie_rows'])
                while len(self.normal_records) > 2*self.capacity:
                    del self.normal_records[next(iter(self.normal_records))]
        except Exception as error:
            raise ValidationBackendError(f'GPU fine normal computation failed: {error}') from error

    def refine(self, source, target, distance, initial):
        try:
            with self.lock:
                return self.gicp(source, target, distance, initial)
        except Exception as error:
            raise ValidationBackendError(f'GPU GICP failed: {error}') from error

    def describe(self):
        return dict(backend='gpu', fine_normals='strict_radius_float64_cuda',
            coarse_normals_and_fpfh='unchanged_cpu',
            normal_calls=self.normal_calls, normal_points=self.normal_points,
            normal_cpu_tie_rows=self.normal_cpu_tie_rows,
            normal_records=dict(self.normal_records), gicp=self.gicp.report())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-gpu', action='store_true', required=True)
    args = parser.parse_args()
    args.backend = 'gpu'
    args.registration_workers = 1
    args.gpu_cache_targets = 4
    from validation_backend import get_backend
    mapping, validation = get_mapping_backend(args), get_backend(args)
    print(json.dumps(dict(mapping=mapping.describe(), validation=validation.describe())))


if __name__ == '__main__':
    main()
