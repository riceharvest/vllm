#!/usr/bin/env bash
# Build standalone AOT Intel Xe2 (BMG-G31 / Arc Pro B70) SYCL extension for Inkling2 XPU.
# Usage: ./build_xe2.sh [device_target]  (default: bmg-g31)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_SO="${SCRIPT_DIR}/../_inkling2_xe2.so"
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
  -o "${OUT_SO}"

echo "Built ${OUT_SO} for ${TARGET}"
