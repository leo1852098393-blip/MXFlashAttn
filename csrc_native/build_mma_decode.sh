#!/bin/bash
# Build the MMA decode prototype in several diagnostic configurations.
#   build_mma_decode.sh [suffix] [extra -D flags...]
set -e
export MACA_PATH=/opt/maca
SRC=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/csrc_native
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
SUFFIX=${1:-}
shift || true
EXTRA="$@"
# Two warps per CTA is the fastest measured configuration: it removes the
# memory-parallelism gap of the single-warp CTA without changing the
# numerical contract (see docs/V1_5_MMA_DECODE_PROTOTYPE.md).
NWARP=${MXFA_NWARP:-2}
SINGLE_BUFFER=${MXFA_SINGLE_BUFFER:-0}
cd "$SRC" || exit 1
OUT=mxmmadec$SUFFIX.so
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 $EXTRA \
    -DMXFA_NWARP=$NWARP -DMXFA_SINGLE_BUFFER=$SINGLE_BUFFER \
    -c mma_decode_kernel.cpp -o mma_decode_kernel$SUFFIX.o 2>&1 | grep -iE "error" | head -10
"$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding.cpp -o mma_decode_binding$SUFFIX.o \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadec$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER=$SINGLE_BUFFER \
  2>&1 | grep -iE "error" | head -10
"$MXCC" -shared -fPIC mma_decode_kernel$SUFFIX.o mma_decode_binding$SUFFIX.o \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o $OUT 2>&1 | grep -iE "error" | head -10
ls -la $OUT
echo BUILD_RC=$?
