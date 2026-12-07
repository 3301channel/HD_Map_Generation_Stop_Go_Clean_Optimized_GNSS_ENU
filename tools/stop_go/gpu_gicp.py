"""Bounded production adapter of the verified NaN-patched Cupoch GICP."""
from collections import OrderedDict
import ctypes
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import open3d as o3d


class PatchedGICP:
    def __init__(self, maximum_clouds=8):
        project = Path(__file__).resolve().parents[2]
        root = project/'runtime/cupoch_patched'
        from gpu_runtime_binding import RUNTIME_SHA256
        for relative, expected in RUNTIME_SHA256.items():
            if hashlib.sha256((project/relative).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f'verified Cupoch runtime changed: {relative}')
        sys.path.insert(0, str(root))
        self.cup = importlib.import_module('cupoch')
        if not Path(self.cup.__file__).resolve().is_relative_to(root):
            raise RuntimeError('a different Cupoch runtime was already imported')
        provenance = json.loads((root/'build_provenance.json').read_text())
        cuda_root = Path(provenance.get('portable_rebuild', {}).get('cuda_root', '/usr/local/cuda'))
        self.cuda = ctypes.CDLL(str(cuda_root/'lib64/libcudart.so'))
        self.cuda.cudaDeviceSynchronize.restype = ctypes.c_int
        self.cuda.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.cuda.cudaGetErrorString.restype = ctypes.c_char_p
        self.synchronize()
        self.maximum_clouds = maximum_clouds
        self.cache = OrderedDict()
        self.calls = self.nonfinite_outputs = self.invalid_inputs = self.invalid_rigid_outputs = 0
        self.gpu_seconds = self.cpu_scoring_seconds = 0.

    def synchronize(self):
        error = self.cuda.cudaDeviceSynchronize()
        if error:
            raise RuntimeError(self.cuda.cudaGetErrorString(error).decode())

    def cloud(self, value):
        points, normals = np.asarray(value.points), np.asarray(value.normals)
        if points.shape != normals.shape or not np.isfinite(points).all() or not np.isfinite(normals).all():
            self.invalid_inputs += 1
            raise ValueError('GICP requires matching finite points and normals')
        # Content binding prevents stale results after a cloud is edited.
        key = (hashlib.sha256(points.tobytes()).digest(), hashlib.sha256(normals.tobytes()).digest())
        if key not in self.cache:
            cloud = self.cup.geometry.PointCloud()
            cloud.points = self.cup.utility.Vector3fVector(np.ascontiguousarray(points,dtype=np.float32))
            cloud.normals = self.cup.utility.Vector3fVector(np.ascontiguousarray(normals,dtype=np.float32))
            self.cache[key] = cloud
            while len(self.cache)>self.maximum_clouds:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def __call__(self, source, target, distance, initial):
        initial = np.asarray(initial)
        if initial.shape != (4,4) or not np.isfinite(initial).all():
            self.invalid_inputs += 1
            raise ValueError('invalid initial transform')
        self.calls += 1
        self.synchronize()
        started = time.perf_counter()
        try:
            result = self.cup.registration.registration_generalized_icp(
                self.cloud(source),self.cloud(target),float(distance),np.asarray(initial,dtype=np.float32),
                self.cup.registration.TransformationEstimationForGeneralizedICP(1e-3),
                self.cup.registration.ICPConvergenceCriteria(1e-6,1e-6,100))
            transform = np.asarray(result.transformation,dtype=np.float64)
            self.synchronize()
            if transform.shape != (4,4) or not np.isfinite(transform).all():
                self.nonfinite_outputs += 1
                raise RuntimeError('nonfinite native GICP transform; no CPU fallback')
            if (not np.allclose(transform[3],[0,0,0,1],atol=1e-5) or
                    not np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=5e-3) or
                    abs(np.linalg.det(transform[:3,:3])-1)>5e-3):
                self.invalid_rigid_outputs += 1
                raise RuntimeError('non-rigid native GICP transform')
        finally:
            self.gpu_seconds += time.perf_counter()-started
        started = time.perf_counter()
        score = o3d.pipelines.registration.evaluate_registration(source,target,distance,transform)
        self.cpu_scoring_seconds += time.perf_counter()-started
        return score

    def report(self):
        return dict(native_calls=self.calls, nonfinite_outputs=self.nonfinite_outputs,
            invalid_inputs=self.invalid_inputs, invalid_rigid_outputs=self.invalid_rigid_outputs,
            native_seconds_including_transfer=self.gpu_seconds,
            cpu_metric_evaluation_seconds=self.cpu_scoring_seconds,
            cached_clouds=len(self.cache), maximum_cached_clouds=self.maximum_clouds,
            cpu_gicp_fallback=False, cpu_gicp_post_refinement=False)
