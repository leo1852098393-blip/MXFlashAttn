#!/bin/bash
# Build the bulk shared-memory copy probe.
#   build_bsm_probe.sh
set -euo pipefail
export MACA_PATH=/opt/maca
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TORCH=/opt/conda/lib/python3.10/site-packages/torch
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
cd "$SCRIPT_DIR"

rm -f mxbsmprobe.so bsm_probe_kernel.o bsm_probe_binding.o bsm_probe2_kernel.o bsm_probe3_kernel.o bsm_probe4_kernel.o bsm_probe6_copybench.o bsm_probe7_kernel.o
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  -c bsm_probe_kernel.cpp -o bsm_probe_kernel.o
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  -c bsm_probe2_kernel.cpp -o bsm_probe2_kernel.o
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  -c bsm_probe3_kernel.cpp -o bsm_probe3_kernel.o
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  -c bsm_probe4_kernel.cpp -o bsm_probe4_kernel.o
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  -c bsm_probe6_copybench.cpp -o bsm_probe6_copybench.o
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  -c bsm_probe7_kernel.cpp -o bsm_probe7_kernel.o
"$MXCC" -fPIC -O2 -std=c++17 -c bsm_probe_binding.cpp -o bsm_probe_binding.o \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxbsmprobe -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100
"$MXCC" -shared -fPIC bsm_probe_kernel.o bsm_probe2_kernel.o bsm_probe3_kernel.o bsm_probe4_kernel.o bsm_probe6_copybench.o bsm_probe7_kernel.o bsm_probe_binding.o \
  -L"$TORCH/lib" -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python -o mxbsmprobe.so
test -s mxbsmprobe.so
ls -la mxbsmprobe.so
echo BUILD_RC=0
