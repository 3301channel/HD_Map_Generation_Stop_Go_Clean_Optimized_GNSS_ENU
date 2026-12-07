"""Float64 CUDA hybrid-index building block, imported only in GPU mode."""
import numpy as np
import open3d as o3d


def tensor(values):
    # Own writable contiguous input for the Python/C++ bridge. CPU snapshots
    # may be read-only; never modify their flags or silently cast to Float32.
    host = np.array(values, dtype=np.float64, order='C', copy=True)
    return o3d.core.Tensor(host, dtype=o3d.core.Dtype.Float64,
                          device=o3d.core.Device('CUDA:0'))


class GPUHybridIndex:
    def __init__(self, points, radius):
        radius = float(radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('CUDA hybrid radius must be finite and positive')
        self.radius = radius
        self.search_radius = np.nextafter(radius + 64*np.finfo(float).eps*max(1., radius), np.inf)
        self.points = points.contiguous() if isinstance(points, o3d.core.Tensor) else tensor(points)
        if (self.points.device != o3d.core.Device('CUDA:0') or
                self.points.dtype != o3d.core.Dtype.Float64 or
                len(self.points.shape) != 2 or self.points.shape[1] != 3):
            raise ValueError('CUDA hybrid target must be Float64 (N,3) on CUDA:0')
        self.index = o3d.core.nns.NearestNeighborSearch(self.points) if len(self.points) else None
        if self.index is not None and not self.index.hybrid_index(self.search_radius):
            raise RuntimeError('CUDA hybrid index construction failed')

    def query_device(self, queries, k):
        if int(k) != k or k < 1:
            raise ValueError('neighbor count must be a positive integer')
        queries = queries.contiguous() if isinstance(queries, o3d.core.Tensor) else tensor(queries)
        if (queries.device != self.points.device or queries.dtype != self.points.dtype or
                len(queries.shape) != 2 or queries.shape[1] != 3):
            raise ValueError('CUDA query must be matching Float64 (N,3) tensor')
        if self.index is None or not len(queries):
            return (o3d.core.Tensor.full((len(queries), int(k)), -1, o3d.core.Dtype.Int64, queries.device),
                    o3d.core.Tensor.zeros((len(queries), int(k)), queries.dtype, queries.device),
                    o3d.core.Tensor.zeros((len(queries),), o3d.core.Dtype.Int64, queries.device))
        return self.index.hybrid_search(queries, self.search_radius, int(k))
