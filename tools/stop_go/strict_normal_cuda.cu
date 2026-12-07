// Isolated strict-neighborhood normal estimation. Compile without fast math,
// with --fmad=false. Inputs/outputs are contiguous CUDA tensors; no CPU fallback.
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
constexpr std::uint8_t kKthTie = 1;
constexpr std::uint8_t kRadiusBoundary = 2;

struct CompensatedSum {
    double sum = 0.;
    double correction = 0.;
    __device__ void Add(double value) {
        const double adjusted = value - correction;
        const double next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
};

__device__ bool Finite3(double x, double y, double z) {
    return isfinite(x) && isfinite(y) && isfinite(z);
}

// Returns the unit eigenvector of the smallest eigenvalue. The three values
// are ascending and rescaled to the input covariance units. Repeated values
// have an arbitrary finite eigenvector; stability is assessed by the caller.
__device__ bool JacobiSmallest(double a[3][3], double normal[3], double values[3]) {
    double scale = 0.;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!isfinite(a[r][c])) return false;
            scale = fmax(scale, fabs(a[r][c]));
        }
    }
    if (!(scale > 0.)) return false;
    double v[3][3] = {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) a[r][c] /= scale;

    bool converged = false;
    for (int iteration = 0; iteration < 64; ++iteration) {
        int p = 0, q = 1;
        double off = fabs(a[0][1]);
        if (fabs(a[0][2]) > off) { p = 0; q = 2; off = fabs(a[0][2]); }
        if (fabs(a[1][2]) > off) { p = 1; q = 2; off = fabs(a[1][2]); }
        const double diagonal = fmax(fabs(a[0][0]), fmax(fabs(a[1][1]), fabs(a[2][2])));
        if (off <= 8. * DBL_EPSILON * fmax(1., diagonal)) {
            converged = true;
            break;
        }
        const double app = a[p][p], aqq = a[q][q], apq = a[p][q];
        const double tau = (aqq - app) / (2. * apq);
        // copysign handles tau == 0 without the old sign(0)=0/0 defect.
        const double t = copysign(1., tau) / (fabs(tau) + hypot(1., tau));
        const double c = 1. / sqrt(1. + t * t);
        const double s = t * c;
        for (int k = 0; k < 3; ++k) {
            if (k == p || k == q) continue;
            const double akp = a[k][p], akq = a[k][q];
            a[k][p] = a[p][k] = c * akp - s * akq;
            a[k][q] = a[q][k] = s * akp + c * akq;
        }
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = a[q][p] = 0.;
        for (int k = 0; k < 3; ++k) {
            const double vkp = v[k][p], vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    if (!converged) return false;
    int order[3] = {0, 1, 2};
    for (int j = 1; j < 3; ++j) {
        const int index = order[j];
        int k = j;
        while (k > 0 && a[order[k - 1]][order[k - 1]] > a[index][index]) {
            order[k] = order[k - 1];
            --k;
        }
        order[k] = index;
    }
    for (int k = 0; k < 3; ++k) {
        values[k] = a[order[k]][order[k]] * scale;
        if (!isfinite(values[k])) return false;
        normal[k] = v[k][order[0]];
    }
    const double length = sqrt((normal[0] * normal[0] + normal[1] * normal[1]) + normal[2] * normal[2]);
    if (!isfinite(length) || !(length > 0.)) return false;
    for (int k = 0; k < 3; ++k) normal[k] /= length;
    // Deterministic sign only; signless normal comparison remains necessary.
    int dominant = 0;
    for (int k = 1; k < 3; ++k)
        if (fabs(normal[k]) > fabs(normal[dominant])) dominant = k;
    if (normal[dominant] < 0.)
        for (int k = 0; k < 3; ++k) normal[k] = -normal[k];
    return Finite3(normal[0], normal[1], normal[2]);
}

__global__ void EstimateNormals(const double* points, const std::int64_t* indices,
                                const std::int64_t* counts, std::int64_t n,
                                std::int64_t width, double* normals, double* eigenvalues) {
    for (std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < n; row += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        normals[3 * row] = 0.; normals[3 * row + 1] = 0.; normals[3 * row + 2] = 1.;
        eigenvalues[3 * row] = eigenvalues[3 * row + 1] = eigenvalues[3 * row + 2] = 0.;
        const std::int64_t count = counts[row];
        if (count <= 0 || count > width) continue;
        const double qx = points[3 * row], qy = points[3 * row + 1], qz = points[3 * row + 2];
        if (!Finite3(qx, qy, qz)) continue;
        CompensatedSum sx, sy, sz;
        bool valid = true;
        for (std::int64_t j = 0; j < count; ++j) {
            const std::int64_t id = indices[row * width + j];
            if (id < 0 || id >= n) { valid = false; break; }
            const double x = points[3 * id] - qx;
            const double y = points[3 * id + 1] - qy;
            const double z = points[3 * id + 2] - qz;
            if (!Finite3(x, y, z)) { valid = false; break; }
            sx.Add(x); sy.Add(y); sz.Add(z);
        }
        if (!valid) continue;
        const double mean_x = sx.sum / count, mean_y = sy.sum / count, mean_z = sz.sum / count;
        if (!Finite3(mean_x, mean_y, mean_z)) continue;
        CompensatedSum xx, xy, xz, yy, yz, zz;
        for (std::int64_t j = 0; j < count; ++j) {
            const std::int64_t id = indices[row * width + j];
            const double x = (points[3 * id] - qx) - mean_x;
            const double y = (points[3 * id + 1] - qy) - mean_y;
            const double z = (points[3 * id + 2] - qz) - mean_z;
            xx.Add(x * x); xy.Add(x * y); xz.Add(x * z);
            yy.Add(y * y); yz.Add(y * z); zz.Add(z * z);
        }
        double covariance[3][3] = {
            {xx.sum / count, xy.sum / count, xz.sum / count},
            {xy.sum / count, yy.sum / count, yz.sum / count},
            {xz.sum / count, yz.sum / count, zz.sum / count}};
        double normal[3], values[3];
        if (!JacobiSmallest(covariance, normal, values)) continue;
        for (int k = 0; k < 3; ++k) eigenvalues[3 * row + k] = values[k];
        // Fewer than three neighbors cannot certify a surface. Preserve finite
        // fallback normal and actual finite spectrum; the caller owns validity.
        if (count >= 3)
            for (int k = 0; k < 3; ++k) normals[3 * row + k] = normal[k];
    }
}

__global__ void FilterNeighbors(const double* points, const std::int64_t* raw_indices,
                                const std::int64_t* raw_counts, std::int64_t n,
                                std::int64_t raw_width, double radius_squared,
                                std::int64_t maximum, std::int64_t* output_indices,
                                std::int64_t* output_counts, std::uint8_t* flags) {
    for (std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < n; row += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        for (std::int64_t j = 0; j < maximum; ++j) output_indices[row * maximum + j] = -1;
        output_counts[row] = 0; flags[row] = 0;
        const std::int64_t count = raw_counts[row];
        if (count < 0 || count > raw_width) continue;
        const double qx = points[3 * row], qy = points[3 * row + 1], qz = points[3 * row + 2];
        if (!Finite3(qx, qy, qz)) continue;
        const double tolerance = 128. * DBL_EPSILON * fmax(1., radius_squared);
        double cutoff_left = 0., cutoff_right = 0.;
        bool have_left = false, have_right = false, valid = true;
        std::int64_t accepted = 0;
        for (std::int64_t j = 0; j < count; ++j) {
            const std::int64_t id = raw_indices[row * raw_width + j];
            if (id == -1) continue;  // padding is not a neighbor
            if (id < -1 || id >= n) { valid = false; break; }
            const double x = points[3 * id] - qx;
            const double y = points[3 * id + 1] - qy;
            const double z = points[3 * id + 2] - qz;
            const double distance_squared = (x * x + y * y) + z * z;
            if (!isfinite(distance_squared)) { valid = false; break; }
            if (fabs(distance_squared - radius_squared) <= tolerance) flags[row] |= kRadiusBoundary;
            if (j == maximum - 1) { cutoff_left = distance_squared; have_left = true; }
            if (j == maximum) { cutoff_right = distance_squared; have_right = true; }
            if (distance_squared < radius_squared && accepted < maximum) {
                output_indices[row * maximum + accepted] = id;
                ++accepted;
            }
        }
        if (!valid) {
            for (std::int64_t j = 0; j < maximum; ++j) output_indices[row * maximum + j] = -1;
            flags[row] = 0;
            continue;
        }
        if (have_left && have_right && fabs(cutoff_left - cutoff_right) <= tolerance)
            flags[row] |= kKthTie;
        output_counts[row] = accepted;
    }
}

cudaError_t SelectDevice(int requested, int* previous) {
    cudaError_t result = cudaGetDevice(previous);
    if (result != cudaSuccess) return result;
    return *previous == requested ? cudaSuccess : cudaSetDevice(requested);
}
cudaError_t RestoreDevice(int previous, int requested, cudaError_t result) {
    if (previous != requested) {
        const cudaError_t restore = cudaSetDevice(previous);
        if (result == cudaSuccess) result = restore;
    }
    return result;
}
bool ValidExtent(std::int64_t n, std::int64_t width) {
    return n >= 0 && width > 0 && n <= std::numeric_limits<std::int64_t>::max() / width &&
           n <= std::numeric_limits<std::int64_t>::max() / 3;
}
int Blocks(std::int64_t n) { return static_cast<int>(std::min<std::int64_t>((n - 1) / 128 + 1, 65535)); }
}  // namespace

extern "C" int hdmap_strict_normal_abi_version() { return 1; }
extern "C" const char* hdmap_strict_normal_error_string(int error) {
    return cudaGetErrorString(static_cast<cudaError_t>(error));
}
extern "C" int hdmap_strict_normal_synchronize(void* stream, int device_id) {
    int previous = -1;
    cudaError_t result = SelectDevice(device_id, &previous);
    if (result != cudaSuccess) return static_cast<int>(result);
    result = cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
    return static_cast<int>(RestoreDevice(previous, device_id, result));
}
extern "C" int hdmap_strict_normal_estimate_f64(
        const double* points, const std::int64_t* indices, const std::int64_t* counts,
        std::int64_t n, std::int64_t width, double* normals, double* eigenvalues,
        void* stream, int device_id) {
    if (!ValidExtent(n, width) || device_id < 0) return static_cast<int>(cudaErrorInvalidValue);
    if (n == 0) return static_cast<int>(cudaSuccess);
    if (!points || !indices || !counts || !normals || !eigenvalues)
        return static_cast<int>(cudaErrorInvalidValue);
    int previous = -1;
    cudaError_t result = SelectDevice(device_id, &previous);
    if (result != cudaSuccess) return static_cast<int>(result);
    EstimateNormals<<<Blocks(n), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        points, indices, counts, n, width, normals, eigenvalues);
    result = cudaGetLastError();
    return static_cast<int>(RestoreDevice(previous, device_id, result));
}
extern "C" int hdmap_strict_normal_filter_f64(
        const double* points, const std::int64_t* raw_indices, const std::int64_t* raw_counts,
        std::int64_t n, std::int64_t raw_width, double radius, std::int64_t maximum,
        std::int64_t* indices, std::int64_t* counts, std::uint8_t* flags,
        void* stream, int device_id) {
    if (!ValidExtent(n, raw_width) || !ValidExtent(n, maximum) || maximum == std::numeric_limits<std::int64_t>::max() ||
        raw_width != maximum + 1 || !std::isfinite(radius) || radius < 0. ||
        !std::isfinite(radius * radius) || device_id < 0)
        return static_cast<int>(cudaErrorInvalidValue);
    if (n == 0) return static_cast<int>(cudaSuccess);
    if (!points || !raw_indices || !raw_counts || !indices || !counts || !flags)
        return static_cast<int>(cudaErrorInvalidValue);
    int previous = -1;
    cudaError_t result = SelectDevice(device_id, &previous);
    if (result != cudaSuccess) return static_cast<int>(result);
    FilterNeighbors<<<Blocks(n), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        points, raw_indices, raw_counts, n, raw_width, radius * radius, maximum, indices, counts, flags);
    result = cudaGetLastError();
    return static_cast<int>(RestoreDevice(previous, device_id, result));
}
