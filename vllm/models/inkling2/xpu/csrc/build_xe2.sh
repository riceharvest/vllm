#!/usr/bin/env bash
# Build standalone AOT Intel Xe2 (BMG-G31 / Arc Pro B70) SYCL extensions for Inkling2 XPU.
# Usage:
#   ./build_xe2.sh [device_target]                # builds _inkling2_xe2.so
#   SYCL_TLA_DIR=/path/to/sycl-tla ./build_xe2.sh # also builds _inkling2_cutlass_xe2.so
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/.."
TARGET="${1:-bmg-g31}"
PYTHON="${PYTHON:-python3}"

TORCH_DIR="$($PYTHON -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
PY_INC="$($PYTHON -c 'import sysconfig; print(sysconfig.get_path("include"))')"

icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device ${TARGET}" \
  -O3 -std=c++20 -shared -fPIC \
  -DTORCH_EXTENSION_NAME=_inkling2_xe2 \
  -I"${TORCH_DIR}/include" \
  -I"${TORCH_DIR}/include/torch/csrc/api/include" \
  -I"${PY_INC}" \
  -L"${TORCH_DIR}/lib" \
  -ltorch -ltorch_cpu -ltorch_xpu -lc10 -lc10_xpu -ltorch_python \
  "${SCRIPT_DIR}/moe_inkling2_xe2.cpp" \
  -o "${OUT_DIR}/_inkling2_xe2.so"
echo "Built ${OUT_DIR}/_inkling2_xe2.so for ${TARGET}"

if [[ -n "${SYCL_TLA_DIR:-}" ]]; then
  icpx -fsycl -fsycl-targets=spir64_gen \
    -Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
    -flink-huge-device-code \
    -Xs "-device ${TARGET} -internal_options -cl-intel-256-GRF-per-thread" \
    -O3 -DNDEBUG -std=c++20 -shared -fPIC -fno-sycl-instrument-device-code \
    -DCUTLASS_ENABLE_HEADERS_ONLY -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET -DCUTLASS_VERSIONS_GENERATED \
    -DTORCH_EXTENSION_NAME=_inkling2_cutlass_xe2 \
    -I"${SYCL_TLA_DIR}/include" \
    -I"${SYCL_TLA_DIR}/tools/util/include" \
    -I"${SYCL_TLA_DIR}/applications" \
    -I"${TORCH_DIR}/include" \
    -I"${TORCH_DIR}/include/torch/csrc/api/include" \
    -I"${PY_INC}" \
    -L"${TORCH_DIR}/lib" \
    -ltorch -ltorch_cpu -ltorch_xpu -lc10 -lc10_xpu -ltorch_python \
    "${SCRIPT_DIR}/cutlass_inkling2_xe2.cpp" \
    -o "${OUT_DIR}/_inkling2_cutlass_xe2.so"
  echo "Built ${OUT_DIR}/_inkling2_cutlass_xe2.so for ${TARGET}"
fi
