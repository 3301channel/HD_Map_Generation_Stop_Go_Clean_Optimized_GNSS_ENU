// Isolated FP64 implementation of visibility_evidence._frame_masks.
// Neighbour search is performed by the caller. No CPU fallback or thresholds
// relaxed for the GPU. Compile without fast-math and with --fmad=false.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cfloat>

namespace {
constexpr int kNeighbours = 12;
constexpr double kPi = 3.141592653589793238462643383279502884;

__device__ double PointRange(double x, double y, double z) {
    return sqrt((x*x+y*y)+z*z);
}

__global__ void PrepareDirections(const double* q, std::int64_t count,
                                  double* directions, double* ranges) {
    for (std::int64_t row=static_cast<std::int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         row<count; row+=static_cast<std::int64_t>(blockDim.x)*gridDim.x) {
        const double x=q[3*row], y=q[3*row+1], z=q[3*row+2];
        const double range=PointRange(x,y,z);
        ranges[row]=isfinite(range) ? range : 0.;
        const bool valid=isfinite(range) && range>1.e-6;
        directions[3*row]=valid ? x/range : 0.;
        directions[3*row+1]=valid ? y/range : 0.;
        directions[3*row+2]=valid ? z/range : 0.;
    }
}

template <typename Index, typename Count>
__global__ void FrameMasks(const double* q,
                           const double* target_directions,
                           const double* target_ranges,
                           const Index* indices,
                           const double* squared_distances,
                           const Count* counts,
                           std::int64_t query_count,
                           std::int64_t target_count,
                           double radius,
                           double radial_margin,
                           std::uint8_t* supported,
                           std::uint8_t* contradicted,
                           double* excess_output, std::uint8_t* boundary_guard) {
    for (std::int64_t row = static_cast<std::int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         row < query_count;
         row += static_cast<std::int64_t>(blockDim.x)*gridDim.x) {
        supported[row] = 0;
        contradicted[row] = 0;
        excess_output[row] = 0.;
        boundary_guard[row] = 0;
        if (radius <= 0. || counts[row] < kNeighbours) continue;
        // Contract: hybrid_search sorted the first 12 neighbours by distance.
        // A missing/sentinel neighbour is never indexed into target memory.
        bool valid = true;
        const std::int64_t offset = row*kNeighbours;
        for (int j=0; j<kNeighbours; ++j) {
            const std::int64_t id = static_cast<std::int64_t>(indices[offset+j]);
            const double d2 = squared_distances[offset+j];
            valid = valid && id >= 0 && id < target_count && isfinite(d2) && d2 >= 0.;
        }
        if (!valid) continue;
        const double distance = sqrt(squared_distances[offset+kNeighbours-1]);
        if (!isfinite(distance) || distance > radius) continue;

        const double x=q[3*row], y=q[3*row+1], z=q[3*row+2];
        const double range = PointRange(x,y,z);
        if (!isfinite(range) || range <= 1.e-6) continue;
        const double dx=x/range, dy=y/range, dz=z/range;
        const double azimuth=atan2(dy,dx);
        const double elevation=asin(fmin(1.,fmax(-1.,dz)));
        double angles[kNeighbours];
        double minimum_range=CUDART_INF;
        for (int j=0; j<kNeighbours; ++j) {
            const std::int64_t id=static_cast<std::int64_t>(indices[offset+j]);
            const double nx=target_directions[3*id];
            const double ny=target_directions[3*id+1];
            const double nz=target_directions[3*id+2];
            const double hit_range=target_ranges[id];
            if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz) || !isfinite(hit_range)) {
                valid=false;
                break;
            }
            // NumPy remainder with a positive divisor is nonnegative, unlike
            // C fmod for negative inputs. Preserve the [-pi, pi) convention.
            double da=fmod((atan2(ny,nx)-azimuth)+kPi,2.*kPi);
            if (da < 0.) da += 2.*kPi;
            da -= kPi;
            const double de=asin(fmin(1.,fmax(-1.,nz)))-elevation;
            angles[j]=atan2(de,da);
            minimum_range=fmin(minimum_range,hit_range);
        }
        if (!valid) continue;
        // Twelve local doubles, ascending sort. Equal-angle ordering has no
        // effect on consecutive gaps; no indices/ranges are reordered here.
        for (int j=1; j<kNeighbours; ++j) {
            const double value=angles[j];
            int k=j;
            while (k>0 && angles[k-1]>value) {
                angles[k]=angles[k-1];
                --k;
            }
            angles[k]=value;
        }
        double maximum_gap=(angles[0]+2.*kPi)-angles[kNeighbours-1];
        for (int j=1; j<kNeighbours; ++j) maximum_gap=fmax(maximum_gap,angles[j]-angles[j-1]);
        // Diagnostic guard only. Keep the original enclosure comparison and
        // all arithmetic below unchanged; caller repairs these rows with CPU.
        if (fabs(maximum_gap - (kPi-1.e-6)) <= 128.*DBL_EPSILON*fmax(1.,fabs(maximum_gap)))
            boundary_guard[row] |= 1;
        const bool enclosing=maximum_gap < kPi-1.e-6;
        const double margin=radial_margin+minimum_range*distance;
        const double excess=(minimum_range-range)-margin;
        // Original masks retain excess for every eligible neighbourhood,
        // including a non-enclosing neighbourhood whose support is false.
        excess_output[row]=excess;
        supported[row]=static_cast<std::uint8_t>(enclosing);
        contradicted[row]=static_cast<std::uint8_t>(enclosing && excess > 0.);
    }
}

cudaError_t SelectDevice(int requested, int* previous) {
    cudaError_t result=cudaGetDevice(previous);
    if (result != cudaSuccess) return result;
    if (*previous != requested) return cudaSetDevice(requested);
    return cudaSuccess;
}
cudaError_t RestoreDevice(int previous, int requested, cudaError_t result) {
    if (previous != requested) {
        const cudaError_t restore=cudaSetDevice(previous);
        if (result == cudaSuccess) result=restore;
    }
    return result;
}
}  // namespace

extern "C" int hdmap_ray_kernel_abi_version() { return 2; }
extern "C" int hdmap_ray_neighbours() { return kNeighbours; }
extern "C" const char* hdmap_ray_cuda_error_string(int error) {
    return cudaGetErrorString(static_cast<cudaError_t>(error));
}

// Contiguous Float64 points(M,3) -> Float64 directions(M,3), ranges(M).
// Invalid/nonfinite norms produce zero directions; finite small norms are
// retained in ranges, nonfinite norms become zero. No points are removed.
extern "C" int hdmap_ray_prepare_f64(const double* q, std::int64_t count,
                                    double* directions, double* ranges,
                                    void* stream, int device_id) {
    if (count<0 || device_id<0) return static_cast<int>(cudaErrorInvalidValue);
    if (count==0) return static_cast<int>(cudaSuccess);
    if (!q || !directions || !ranges) return static_cast<int>(cudaErrorInvalidValue);
    int previous=-1;
    cudaError_t result=SelectDevice(device_id,&previous);
    if (result!=cudaSuccess) return static_cast<int>(result);
    constexpr unsigned threads=128;
    const unsigned blocks=static_cast<unsigned>(
        std::min<std::int64_t>(65535,1+(count-1)/threads));
    PrepareDirections<<<blocks,threads,0,reinterpret_cast<cudaStream_t>(stream)>>>(
        q,count,directions,ranges);
    result=cudaGetLastError();
    return static_cast<int>(RestoreDevice(previous,device_id,result));
}

// q/directions/ranges/distance2 are double GPU pointers. indices/counts are
// signed Int32 or Int64, each independently selected by *_element_bytes.
// Output allocations are caller-owned contiguous Q UInt8/UInt8/Float64 arrays.
// stream may be nullptr (legacy default stream). Success means queued, not
// completed; call hdmap_ray_cuda_synchronize before releasing input/output refs.
extern "C" int hdmap_ray_frame_masks_f64(
        const double* q, const double* target_directions, const double* target_ranges,
        const void* indices, const double* squared_distances, const void* counts,
        std::int64_t query_count, std::int64_t target_count,
        int index_element_bytes, int count_element_bytes,
        double radius, double radial_margin,
        std::uint8_t* supported, std::uint8_t* contradicted, double* excess,
        std::uint8_t* boundary_guard, void* stream, int device_id) {
    if (query_count < 0 || target_count < 0 || device_id < 0 ||
        (index_element_bytes != 4 && index_element_bytes != 8) ||
        (count_element_bytes != 4 && count_element_bytes != 8) ||
        !std::isfinite(radius) || !std::isfinite(radial_margin) || radial_margin < 0.)
        return static_cast<int>(cudaErrorInvalidValue);
    if (query_count == 0) return static_cast<int>(cudaSuccess);
    if (!q || !indices || !squared_distances || !counts || !supported || !contradicted || !excess || !boundary_guard ||
        (target_count > 0 && (!target_directions || !target_ranges)))
        return static_cast<int>(cudaErrorInvalidValue);
    int previous=-1;
    cudaError_t result=SelectDevice(device_id,&previous);
    if (result != cudaSuccess) return static_cast<int>(result);
    constexpr unsigned threads=128;
    const unsigned blocks=static_cast<unsigned>(
        std::min<std::int64_t>(65535,1+(query_count-1)/threads));
    cudaStream_t cuda_stream=reinterpret_cast<cudaStream_t>(stream);
#define LAUNCH(INDEX, COUNT) FrameMasks<INDEX,COUNT><<<blocks,threads,0,cuda_stream>>>( \
    q,target_directions,target_ranges,static_cast<const INDEX*>(indices),squared_distances, \
    static_cast<const COUNT*>(counts),query_count,target_count,radius,radial_margin, \
    supported,contradicted,excess,boundary_guard)
    if (index_element_bytes == 8 && count_element_bytes == 8) { LAUNCH(std::int64_t,std::int64_t); }
    else if (index_element_bytes == 8) { LAUNCH(std::int64_t,std::int32_t); }
    else if (count_element_bytes == 8) { LAUNCH(std::int32_t,std::int64_t); }
    else { LAUNCH(std::int32_t,std::int32_t); }
#undef LAUNCH
    result=cudaGetLastError();
    return static_cast<int>(RestoreDevice(previous,device_id,result));
}

extern "C" int hdmap_ray_cuda_synchronize(void* stream,int device_id) {
    if (device_id < 0) return static_cast<int>(cudaErrorInvalidValue);
    int previous=-1;
    cudaError_t result=SelectDevice(device_id,&previous);
    if (result != cudaSuccess) return static_cast<int>(result);
    result=cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
    return static_cast<int>(RestoreDevice(previous,device_id,result));
}
