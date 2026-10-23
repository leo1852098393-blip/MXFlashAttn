#!/bin/bash
set -x
export MACA_PATH=/opt/maca
SRC=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/csrc_native
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
cd "$SRC" || exit 1
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 -c shfl_probe.cpp -o shfl_probe.o 2>&1 | grep -iE "error" | head -10
"$MXCC" -fPIC -O2 -std=c++17 -c shfl_probe_binding.cpp -o shfl_probe_binding.o \
  -I/opt/conda/lib/python3.10/site-packages/torch/include -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxshflprobe -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 2>&1 | grep -iE "error" | head -10
"$MXCC" -shared -fPIC shfl_probe.o shfl_probe_binding.o \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python -o mxshflprobe.so 2>&1 | grep -iE "error" | head -10
ls -la mxshflprobe.so 2>/dev/null
