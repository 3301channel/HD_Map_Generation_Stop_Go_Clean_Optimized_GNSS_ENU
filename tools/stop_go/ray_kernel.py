"""Native FP64 CUDA frame masks with Open3D tensor inputs/outputs.

launch() synchronizes the Open3D producer before passing pointers, then waits
for the custom default-stream kernel before releasing DLPack capsules. It
returns GPU tensors; it never calls .cpu()/.numpy() or a CPU geometry fallback.
"""
from pathlib import Path
import ctypes as ct
import math


class _DLDevice(ct.Structure):
    _fields_ = [('device_type', ct.c_int), ('device_id', ct.c_int)]


class _DLDataType(ct.Structure):
    _fields_ = [('code', ct.c_uint8), ('bits', ct.c_uint8), ('lanes', ct.c_uint16)]


class _DLTensor(ct.Structure):
    _fields_ = [('data', ct.c_void_p), ('device', _DLDevice), ('ndim', ct.c_int),
                ('dtype', _DLDataType), ('shape', ct.POINTER(ct.c_int64)),
                ('strides', ct.POINTER(ct.c_int64)), ('byte_offset', ct.c_uint64)]


class _DLManagedTensor(ct.Structure):
    _fields_ = [('dl_tensor', _DLTensor), ('manager_ctx', ct.c_void_p), ('deleter', ct.c_void_p)]


class _DLPackVersion(ct.Structure):
    _fields_ = [('major', ct.c_uint32), ('minor', ct.c_uint32)]


class _DLManagedTensorVersioned(ct.Structure):
    _fields_ = [('version', _DLPackVersion), ('manager_ctx', ct.c_void_p),
                ('deleter', ct.c_void_p), ('flags', ct.c_uint64), ('dl_tensor', _DLTensor)]


_capsule_name = ct.pythonapi.PyCapsule_GetName
_capsule_name.argtypes = [ct.py_object]
_capsule_name.restype = ct.c_char_p
_capsule_pointer = ct.pythonapi.PyCapsule_GetPointer
_capsule_pointer.argtypes = [ct.py_object, ct.c_char_p]
_capsule_pointer.restype = ct.c_void_p


class DLPackLease:
    """Borrow a tensor's GPU pointer while retaining BOTH tensor and capsule.

    This does not consume/rename a capsule or call its deleter. The capsule
    performs its normal release only after the native work is synchronized.
    Never keep only .pointer and discard this owner before kernel completion.
    """
    def __init__(self, tensor, *, writable=False):
        self.tensor = tensor
        self.capsule = tensor.to_dlpack()
        name = _capsule_name(self.capsule)
        if name not in (b'dltensor', b'dltensor_versioned'):
            raise ValueError(f'expected a fresh DLPack capsule, got {name!r}')
        raw = _capsule_pointer(self.capsule, name)
        if name == b'dltensor':
            managed = ct.cast(raw, ct.POINTER(_DLManagedTensor)).contents
            value = managed.dl_tensor
        elif name == b'dltensor_versioned':
            managed = ct.cast(raw, ct.POINTER(_DLManagedTensorVersioned)).contents
            if managed.version.major != 1:
                raise ValueError('unsupported versioned DLPack major version')
            if writable and managed.flags & 1:
                raise ValueError('output DLPack tensor is read-only')
            value = managed.dl_tensor
        else:
            raise ValueError(f'expected a fresh DLPack capsule, got {name!r}')
        if value.device.device_type != 2:  # kDLCUDA; CPU and CUDAHost not accepted
            raise ValueError('native ray kernel requires CUDA device memory')
        if value.dtype.lanes != 1 or value.dtype.bits % 8:
            raise ValueError('packed/vector DLPack dtypes are unsupported')
        self.shape = tuple(int(value.shape[i]) for i in range(value.ndim))
        if value.strides:
            expected = 1
            for dim in reversed(range(value.ndim)):
                if self.shape[dim] > 1 and value.strides[dim] != expected:
                    raise ValueError('DLPack tensor must be C-contiguous')
                expected *= self.shape[dim]
        self.device_id = int(value.device.device_id)
        self.dtype_code = int(value.dtype.code)
        self.element_bytes = int(value.dtype.bits)//8
        self.pointer = ct.c_void_p((value.data or 0)+int(value.byte_offset))


class RayKernel:
    def __init__(self, library_path=None):
        path = Path(library_path or Path(__file__).with_name('libray_cuda.so')).resolve()
        self.path = path
        self.lib = ct.CDLL(str(path))
        self.lib.hdmap_ray_kernel_abi_version.argtypes = []
        self.lib.hdmap_ray_kernel_abi_version.restype = ct.c_int
        self.lib.hdmap_ray_neighbours.argtypes = []
        self.lib.hdmap_ray_neighbours.restype = ct.c_int
        if self.lib.hdmap_ray_kernel_abi_version() != 2 or self.lib.hdmap_ray_neighbours() != 12:
            raise RuntimeError('ray kernel ABI/neighbour-count mismatch')
        self.lib.hdmap_ray_frame_masks_f64.argtypes = (
            [ct.c_void_p]*6 + [ct.c_int64]*2 + [ct.c_int]*2 + [ct.c_double]*2
            + [ct.c_void_p]*5 + [ct.c_int])
        self.lib.hdmap_ray_frame_masks_f64.restype = ct.c_int
        self.lib.hdmap_ray_prepare_f64.argtypes = [ct.c_void_p,ct.c_int64,
                                                  ct.c_void_p,ct.c_void_p,
                                                  ct.c_void_p,ct.c_int]
        self.lib.hdmap_ray_prepare_f64.restype = ct.c_int
        self.lib.hdmap_ray_cuda_synchronize.argtypes = [ct.c_void_p, ct.c_int]
        self.lib.hdmap_ray_cuda_synchronize.restype = ct.c_int
        self.lib.hdmap_ray_cuda_error_string.argtypes = [ct.c_int]
        self.lib.hdmap_ray_cuda_error_string.restype = ct.c_char_p

    def _check(self, code, stage):
        if code:
            message = self.lib.hdmap_ray_cuda_error_string(code).decode('utf-8', errors='replace')
            raise RuntimeError(f'{stage}: CUDA error {code}: {message}; no CPU fallback')

    def prepare(self, q):
        """Return CUDA Float64 (directions[M,3], ranges[M]) for Float64 q[M,3].

        The ray kernel uses the identical non-FMA sum/sqrt/division sequence.
        Norm <= 1e-6 or nonfinite yields zero direction. Finite small norms
        remain in ranges; nonfinite norms yield range zero. Caller must keep
        the normal _finite_points filtering before constructing a target NN
        index: this function does not remove invalid rows.
        """
        import open3d as o3d
        if not isinstance(q,o3d.core.Tensor):
            raise TypeError('q must be an Open3D core tensor')
        if q.device.get_type() != o3d.core.Device.CUDA:
            raise ValueError('q must be a CUDA tensor')
        if q.dtype != o3d.core.Dtype.Float64:
            raise TypeError('q must be Float64')
        if not q.is_contiguous():
            raise ValueError('q must be C-contiguous')
        shape=tuple(q.shape)
        if len(shape)!=2 or shape[1]!=3:
            raise ValueError('q must have shape (M,3)')
        count=shape[0]
        device=q.device
        outputs=(o3d.core.Tensor.empty((count,3),q.dtype,device),
                 o3d.core.Tensor.empty((count,),q.dtype,device))
        if count==0:
            return outputs
        o3d.core.cuda.synchronize(device)
        leases=[DLPackLease(q),*(DLPackLease(value,writable=True) for value in outputs)]
        if any(lease.device_id!=device.get_id() or lease.dtype_code!=2
               or lease.element_bytes!=8 for lease in leases):
            raise ValueError('DLPack metadata differs from Float64 CUDA tensors')
        code=self.lib.hdmap_ray_prepare_f64(leases[0].pointer,count,
            leases[1].pointer,leases[2].pointer,None,device.get_id())
        sync_code=self.lib.hdmap_ray_cuda_synchronize(None,device.get_id())
        self._check(code,'ray prepare launch')
        self._check(sync_code,'ray prepare synchronize')
        return outputs

    def launch(self, q, target_dirs, target_ranges, indices, distance2, counts,
               radius, margin, *, return_guard=False):
        """Return (support UInt8, conflict UInt8, excess Float64) CUDA tensors.

        return_guard=True additionally returns UInt8 boundary diagnostics;
        bit 1 marks an enclosure-gap value near pi-1e-6 for explicit CPU repair.
        This does not change the kernel comparison or any acceptance threshold.

        All inputs must be contiguous and on the same CUDA device. q and dirs
        are (Q,3)/(N,3); ranges is (N,) or (N,1); indices/distance2 are (Q,12),
        sorted nearest first; counts is (Q,) or (Q,1), with missing neighbours
        indicated by count<12. Integer tensors independently support Int32/64.
        q is already transformed and finite with nonzero range. No approximate
        thresholds or missing-neighbour substitution are applied.

        Synchronization is explicit: Open3D producer completion before native
        access, default-stream completion before releasing capsule owners.
        """
        import open3d as o3d
        inputs = (q, target_dirs, target_ranges, indices, distance2, counts)
        if not all(isinstance(value, o3d.core.Tensor) for value in inputs):
            raise TypeError('all geometry inputs must be Open3D core tensors')
        device = q.device
        if device.get_type() != o3d.core.Device.CUDA:
            raise ValueError('q must be a CUDA tensor')
        if any(value.device != device for value in inputs):
            raise ValueError('all input tensors must use the same CUDA device')
        if any(not value.is_contiguous() for value in inputs):
            raise ValueError('all input tensors must be C-contiguous')
        fp64 = o3d.core.Dtype.Float64
        if any(value.dtype != fp64 for value in (q,target_dirs,target_ranges,distance2)):
            raise TypeError('q/directions/ranges/distance2 must be Float64')
        integer_types = (o3d.core.Dtype.Int32, o3d.core.Dtype.Int64)
        if indices.dtype not in integer_types or counts.dtype not in integer_types:
            raise TypeError('indices/counts must be Int32 or Int64')
        qshape, tshape = tuple(q.shape), tuple(target_dirs.shape)
        if len(qshape) != 2 or qshape[1] != 3 or len(tshape) != 2 or tshape[1] != 3:
            raise ValueError('q and target_dirs must have shapes (Q,3) and (N,3)')
        nq, nt = qshape[0], tshape[0]
        if tuple(indices.shape) != (nq,12) or tuple(distance2.shape) != (nq,12):
            raise ValueError('indices and distance2 must have shape (Q,12)')
        if tuple(counts.shape) not in ((nq,),(nq,1)) or tuple(target_ranges.shape) not in ((nt,),(nt,1)):
            raise ValueError('counts/ranges have inconsistent lengths')
        radius, margin = float(radius), float(margin)
        if not math.isfinite(radius) or not math.isfinite(margin) or margin < 0:
            raise ValueError('radius must be finite and margin finite/nonnegative')
        outputs = (
            o3d.core.Tensor.empty((nq,),o3d.core.Dtype.UInt8,device),
            o3d.core.Tensor.empty((nq,),o3d.core.Dtype.UInt8,device),
            o3d.core.Tensor.empty((nq,),fp64,device),
            o3d.core.Tensor.empty((nq,),o3d.core.Dtype.UInt8,device))
        if nq == 0:
            return outputs if return_guard else outputs[:3]
        o3d.core.cuda.synchronize(device)
        # Leases remain in this frame until the explicit native synchronization.
        leases = [DLPackLease(value) for value in inputs]
        output_leases = [DLPackLease(value,writable=True) for value in outputs]
        if any(lease.device_id != device.get_id() for lease in leases+output_leases):
            raise ValueError('DLPack device IDs differ from Open3D tensor metadata')
        if any(lease.dtype_code != 2 or lease.element_bytes != 8 for lease in (leases[0],leases[1],leases[2],leases[4])):
            raise TypeError('DLPack floating-point metadata differs from Float64 inputs')
        if any(lease.dtype_code != 0 or lease.element_bytes not in (4,8) for lease in (leases[3],leases[5])):
            raise TypeError('DLPack integer metadata differs from NN inputs')
        pointers = [lease.pointer for lease in leases]
        out_pointers = [lease.pointer for lease in output_leases]
        code = self.lib.hdmap_ray_frame_masks_f64(
            *pointers,nq,nt,leases[3].element_bytes,leases[5].element_bytes,
            radius,margin,*out_pointers,None,device.get_id())
        # Synchronize even when launch reports an error: a device-restore error
        # can occur after a successful enqueue; owners must outlive that work.
        sync_code=self.lib.hdmap_ray_cuda_synchronize(None,device.get_id())
        self._check(code,'ray kernel launch')
        self._check(sync_code,'ray kernel synchronize')
        return outputs if return_guard else outputs[:3]


_default_kernel = None


def prepare(q):
    """Convenience entry point; see RayKernel.prepare for invalid-row policy."""
    global _default_kernel
    if _default_kernel is None:
        _default_kernel = RayKernel()
    return _default_kernel.prepare(q)


def launch(q,target_dirs,target_ranges,indices,distance2,counts,radius,margin, *, return_guard=False):
    """Convenience entry point; see RayKernel.launch for dtype/stream contracts."""
    global _default_kernel
    if _default_kernel is None:
        _default_kernel = RayKernel()
    return _default_kernel.launch(q,target_dirs,target_ranges,indices,distance2,counts,radius,margin,return_guard=return_guard)
