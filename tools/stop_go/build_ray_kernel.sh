#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
CUDA_TOOLKIT_ROOT=$(cd -- "$(dirname -- "$NVCC")/.." && pwd)
"$NVCC" -std=c++17 -O3 -arch=sm_89 --fmad=false \
  -Xcompiler=-fPIC -shared "$ROOT/ray_cuda.cu" \
  -Xlinker=-rpath -Xlinker="$CUDA_TOOLKIT_ROOT/lib64" \
  -o "$ROOT/libray_cuda.so"
