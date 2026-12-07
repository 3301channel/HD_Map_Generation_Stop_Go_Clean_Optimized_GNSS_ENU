#!/usr/bin/env bash
set -euo pipefail
NORMAL_KERNEL_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
NORMAL_NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
NORMAL_CUDA_ROOT=$(cd -- "$(dirname -- "$NORMAL_NVCC")/.." && pwd)
# No --use_fast_math. Prevent FMA contraction in radius/covariance arithmetic.
"$NORMAL_NVCC" -std=c++17 -O3 -arch=sm_89 --fmad=false \
  --ftz=false --prec-div=true --prec-sqrt=true \
  -Xcompiler=-fPIC -shared "$NORMAL_KERNEL_ROOT/strict_normal_cuda.cu" \
  -Xlinker=-rpath -Xlinker="$NORMAL_CUDA_ROOT/lib64" \
  -o "$NORMAL_KERNEL_ROOT/libstrict_normal_cuda.so"
