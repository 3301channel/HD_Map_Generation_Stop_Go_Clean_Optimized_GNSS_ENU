"""Experimental strict-radius GPU normals, retaining original FP64 geometry.

Mixed output is FP64 search/covariance/eigensolve followed by an FP32 cast.
It is NOT pure FP32 normal estimation. Kth-cutoff ties are resolved explicitly
by the original CPU tree; all its construction, transfer and repair is timed.
No production module is changed or imported by this backend.
"""
import time
import numpy as np


def run_strict_normals(points, radius, *, max_nn=50, output_dtype='float64',
                       collect_diagnostics=True):
    import open3d as o3d
    from strict_normal_kernel import StrictNormalKernel
    value = np.asarray(points)
    if value.dtype != np.float64:
        raise ValueError('original float64 coordinates required; cannot undo FP32 rounding')
    if value.ndim != 2 or value.shape[1] != 3 or not len(value):
        raise ValueError('points must be nonempty (N,3)')
    if not np.isfinite(value).all():
        raise ValueError('points must be finite')
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(radius*radius) or radius*radius == 0:
        raise ValueError('radius and squared radius must be finite and positive')
    if int(max_nn) != max_nn or max_nn < 3:
        raise ValueError('max_nn must be an integer >=3')
    if output_dtype not in ('float64', 'float32'):
        raise ValueError('output_dtype must be float64 or float32')
    max_nn = int(max_nn)
    dev = o3d.core.Device('CUDA:0')
    o3d.core.cuda.synchronize(dev)
    start = time.perf_counter()
    working = np.array(value, dtype=np.float64, order='C', copy=True)
    p = o3d.core.Tensor(working, o3d.core.Dtype.Float64, dev)
    # Expand candidate search only. The custom kernel re-evaluates d²<r²
    # from original coordinates; expanded-radius points are never accepted.
    search_radius = np.nextafter(float(radius)+64*np.finfo(float).eps*max(1., radius), np.inf)
    nns = o3d.core.nns.NearestNeighborSearch(p)
    if not nns.hybrid_index(search_radius):
        raise RuntimeError('CUDA hybrid index failed; no silent CPU fallback')
    raw_ids, _, raw_counts = nns.hybrid_search(p, search_radius, max_nn+1)
    kernel = StrictNormalKernel()
    ids, counts, flags_device = kernel.filter_neighbors(p, raw_ids, raw_counts, radius, max_nn)
    flags = flags_device.cpu().numpy().copy()
    tie_rows = np.flatnonzero(flags & 1)
    search_finished = time.perf_counter()
    if len(tie_rows):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(working))
        tree = o3d.geometry.KDTreeFlann(cloud)
        repair_ids = np.full((len(tie_rows), max_nn), -1, dtype=np.int64)
        repair_counts = np.zeros(len(tie_rows), dtype=np.int64)
        for row, source in enumerate(tie_rows):
            count, neighbors, _ = tree.search_hybrid_vector_3d(working[source], radius, max_nn)
            repair_ids[row, :count] = neighbors
            repair_counts[row] = count
        row_gpu = o3d.core.Tensor(tie_rows, o3d.core.Dtype.Int64, dev)
        ids[row_gpu] = o3d.core.Tensor(repair_ids, o3d.core.Dtype.Int64, dev)
        counts[row_gpu] = o3d.core.Tensor(repair_counts, o3d.core.Dtype.Int64, dev)
    o3d.core.cuda.synchronize(dev)
    repaired = time.perf_counter()
    normals, eigenvalues = kernel.run(p, ids, counts)
    if output_dtype == 'float32':
        normals = normals.to(o3d.core.Dtype.Float32)
    normals_cpu = normals.cpu().numpy().copy()
    eigen_cpu = eigenvalues.cpu().numpy().copy()
    counts_cpu = counts.cpu().numpy().copy()
    o3d.core.cuda.synchronize(dev)
    largest = np.maximum(eigen_cpu[:, 2], 0.)
    gap = (eigen_cpu[:, 1]-eigen_cpu[:, 0])/np.maximum(eigen_cpu[:, 2], 1e-15)
    normal_valid = ((counts_cpu >= 3) & np.isfinite(eigen_cpu).all(axis=1) &
                    (largest > 0.) & (eigen_cpu[:, 1] > 64*np.finfo(float).eps*largest) &
                    (gap >= 1e-3))
    finished = time.perf_counter()
    indices_cpu = ids.cpu().numpy().copy() if collect_diagnostics else None
    diagnostic_finished = time.perf_counter()
    return dict(name=f'strict_cuda_fp64_output_{output_dtype}', device=str(dev),
        dtype=output_dtype, computation_dtype='float64', normals=normals_cpu,
        points=working, indices=indices_cpu, counts=counts_cpu,
        eigenvalues=eigen_cpu, normal_valid=normal_valid,
        explicit_cpu_tie_rows=int(len(tie_rows)), boundary_rows=int(np.count_nonzero(flags & 2)),
        mixed_precision_output=(output_dtype == 'float32'),
        diagnostics_collected=bool(collect_diagnostics),
        timing=dict(end_to_end_seconds=finished-start,
                    construct_upload_search_filter_seconds=search_finished-start,
                    explicit_cpu_tie_repair_seconds=repaired-search_finished,
                    covariance_eigen_download_validity_seconds=finished-repaired,
                    neighborhood_diagnostics_seconds_excluded=diagnostic_finished-finished))
