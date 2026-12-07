"""Native strict-neighborhood CUDA normals with GPU-only tensor outputs.

Float64 coordinates/covariances/Jacobi arithmetic; a later Float32 output cast
is mixed precision, not a claim of pure Float32 equivalence. No CPU fallback.
"""
from pathlib import Path
import ctypes as ct
import math

from ray_kernel import DLPackLease

FLAG_KTH_TIE = 1
FLAG_RADIUS_BOUNDARY = 2


class StrictNormalKernel:
    def __init__(self, library_path=None):
        self.path = Path(library_path or Path(__file__).with_name('libstrict_normal_cuda.so')).resolve()
        self.lib = ct.CDLL(str(self.path))
        self.lib.hdmap_strict_normal_abi_version.argtypes = []
        self.lib.hdmap_strict_normal_abi_version.restype = ct.c_int
        if self.lib.hdmap_strict_normal_abi_version() != 1:
            raise RuntimeError('strict normal ABI mismatch')
        self.lib.hdmap_strict_normal_estimate_f64.argtypes = (
            [ct.c_void_p] * 3 + [ct.c_int64] * 2 + [ct.c_void_p] * 3 + [ct.c_int])
        self.lib.hdmap_strict_normal_estimate_f64.restype = ct.c_int
        self.lib.hdmap_strict_normal_filter_f64.argtypes = (
            [ct.c_void_p] * 3 + [ct.c_int64] * 2 + [ct.c_double, ct.c_int64] +
            [ct.c_void_p] * 4 + [ct.c_int])
        self.lib.hdmap_strict_normal_filter_f64.restype = ct.c_int
        self.lib.hdmap_strict_normal_synchronize.argtypes = [ct.c_void_p, ct.c_int]
        self.lib.hdmap_strict_normal_synchronize.restype = ct.c_int
        self.lib.hdmap_strict_normal_error_string.argtypes = [ct.c_int]
        self.lib.hdmap_strict_normal_error_string.restype = ct.c_char_p

    def _check(self, code, stage):
        if code:
            message = self.lib.hdmap_strict_normal_error_string(code).decode('utf-8', errors='replace')
            raise RuntimeError(f'{stage}: CUDA error {code}: {message}; no CPU fallback')

    @staticmethod
    def _inputs(points, indices, counts):
        import open3d as o3d
        values = (points, indices, counts)
        if not all(isinstance(value, o3d.core.Tensor) for value in values):
            raise TypeError('points, indices and counts must be Open3D core tensors')
        if points.device.get_type() != o3d.core.Device.CUDA:
            raise ValueError('strict normal inputs must be CUDA tensors')
        if any(value.device != points.device for value in values):
            raise ValueError('strict normal inputs must use the same CUDA device')
        if any(not value.is_contiguous() for value in values):
            raise ValueError('strict normal inputs must be C-contiguous')
        if points.dtype != o3d.core.Dtype.Float64:
            raise TypeError('points must be Float64; coordinate rounding is not silently repaired')
        if indices.dtype != o3d.core.Dtype.Int64 or counts.dtype != o3d.core.Dtype.Int64:
            raise TypeError('indices and counts must be Int64')
        shape = tuple(points.shape)
        if len(shape) != 2 or shape[1] != 3:
            raise ValueError('points must have shape (N,3)')
        n = shape[0]
        ishape = tuple(indices.shape)
        if len(ishape) != 2 or ishape[0] != n or ishape[1] < 1 or tuple(counts.shape) != (n,):
            raise ValueError('indices/counts must have shapes (N,K>=1)/(N,)')
        return o3d, points.device, n, ishape[1]

    @staticmethod
    def _leases(values, outputs, device):
        leases = [DLPackLease(value) for value in values]
        output_leases = [DLPackLease(value, writable=True) for value in outputs]
        if any(value.device_id != device.get_id() for value in leases + output_leases):
            raise ValueError('DLPack device differs from tensor metadata')
        if leases[0].dtype_code != 2 or leases[0].element_bytes != 8:
            raise TypeError('DLPack points are not Float64')
        if any(value.dtype_code != 0 or value.element_bytes != 8 for value in leases[1:]):
            raise TypeError('DLPack indices/counts are not Int64')
        return leases, output_leases

    def run(self, points, indices, counts):
        """Return (normals Float64[N,3], ascending eigenvalues Float64[N,3]).

        points are both the dataset and query points in identical row order.
        First counts[row] indices are already strict-radius filtered (and any
        kth ties explicitly repaired by the caller). Padding is ignored.
        Covariance uses query-relative offsets, two passes and compensated
        double summation. Fewer than 3 neighbors/zero covariance/invalid rows
        yield finite fallback normals; the caller MUST use counts/eigengap for
        validity. Kernel convergence/arithmetic failures yield a zero spectrum
        and cannot qualify as a stable normal. No neighbor search occurs here.
        """
        o3d, device, n, width = self._inputs(points, indices, counts)
        outputs = tuple(o3d.core.Tensor.empty((n, 3), o3d.core.Dtype.Float64, device) for _ in range(2))
        if not n:
            return outputs
        o3d.core.cuda.synchronize(device)
        leases, out = self._leases((points, indices, counts), outputs, device)
        if any(value.dtype_code != 2 or value.element_bytes != 8 for value in out):
            raise TypeError('DLPack normal outputs are not Float64')
        code = self.lib.hdmap_strict_normal_estimate_f64(
            *(value.pointer for value in leases), n, width,
            out[0].pointer, out[1].pointer, None, device.get_id())
        # Always wait before releasing either borrowed tensor/capsule owner,
        # including when restoring the caller device failed after a launch.
        sync_code = self.lib.hdmap_strict_normal_synchronize(None, device.get_id())
        self._check(code, 'strict normal launch')
        self._check(sync_code, 'strict normal synchronize')
        return outputs

    def filter_neighbors(self, points, raw_indices, raw_counts, radius, max_nn=50):
        """Return (ids Int64[N,max_nn], counts Int64[N], flags UInt8[N]).

        raw_indices must be sorted nearest first with K=max_nn+1, from a
        Float64 GPU search on these exact points. Recompute ((dx²+dy²)+dz²)
        and retain only d² < radius², preserving input order and padding -1.
        FLAG_KTH_TIE=1: raw kth and k+1 distances differ by <=
        128*DBL_EPSILON*max(1,radius²); caller explicitly repairs these rows.
        FLAG_RADIUS_BOUNDARY=2: any candidate is that close to radius²;
        this is a report flag, not an expanded acceptance threshold.
        Invalid count/index/nonfinite-coordinate rows yield zero neighbors.
        No CPU repair, search, upload or download is hidden in this function.
        """
        o3d, device, n, width = self._inputs(points, raw_indices, raw_counts)
        if isinstance(max_nn, bool) or int(max_nn) != max_nn or max_nn < 1:
            raise ValueError('max_nn must be a positive integer')
        max_nn = int(max_nn)
        if width != max_nn + 1:
            raise ValueError('raw_indices width must be max_nn+1 to detect cutoff ties')
        radius = float(radius)
        if not math.isfinite(radius) or radius < 0 or not math.isfinite(radius * radius):
            raise ValueError('radius and radius squared must be finite and nonnegative')
        outputs = (o3d.core.Tensor.empty((n, max_nn), o3d.core.Dtype.Int64, device),
                   o3d.core.Tensor.empty((n,), o3d.core.Dtype.Int64, device),
                   o3d.core.Tensor.empty((n,), o3d.core.Dtype.UInt8, device))
        if not n:
            return outputs
        o3d.core.cuda.synchronize(device)
        leases, out = self._leases((points, raw_indices, raw_counts), outputs, device)
        if any(value.dtype_code != 0 or value.element_bytes != 8 for value in out[:2]):
            raise TypeError('DLPack filtered indices/counts are not Int64')
        if out[2].dtype_code != 1 or out[2].element_bytes != 1:
            raise TypeError('DLPack flags are not UInt8')
        code = self.lib.hdmap_strict_normal_filter_f64(
            *(value.pointer for value in leases), n, width, radius, max_nn,
            *(value.pointer for value in out), None, device.get_id())
        sync_code = self.lib.hdmap_strict_normal_synchronize(None, device.get_id())
        self._check(code, 'strict neighbor filter launch')
        self._check(sync_code, 'strict neighbor filter synchronize')
        return outputs


_default_kernel = None


def _kernel():
    global _default_kernel
    if _default_kernel is None:
        _default_kernel = StrictNormalKernel()
    return _default_kernel


def run(points, indices, counts):
    return _kernel().run(points, indices, counts)


def filter_neighbors(points, raw_indices, raw_counts, radius, max_nn=50):
    return _kernel().filter_neighbors(points, raw_indices, raw_counts, radius, max_nn)
