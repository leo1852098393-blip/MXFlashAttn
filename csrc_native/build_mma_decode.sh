#!/bin/bash
# Build the MMA decode prototype in several diagnostic configurations.
#   build_mma_decode.sh [suffix] [extra -D flags...]
set -euo pipefail
export MACA_PATH=/opt/maca
SRC=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/csrc_native
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
SUFFIX=${1:-}
if (( $# > 0 )); then
  shift
fi
EXTRA_ARGS=("$@")

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_mma_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

# Two warps per CTA is the fastest measured configuration: it removes the
# memory-parallelism gap of the single-warp CTA without changing the
# numerical contract (see docs/V1_5_MMA_DECODE_PROTOTYPE.md).
NWARP=${MXFA_NWARP:-2}
SINGLE_BUFFER=${MXFA_SINGLE_BUFFER:-0}
V_TRANSPOSE=${MXFA_V_TRANSPOSE:-0}
NATIVE_HALF_CONVERT=${MXFA_NATIVE_HALF_CONVERT:-0}
cd "$SRC" || exit 1
OUT=mxmmadec$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel$SUFFIX.o
BINDING_OBJ=mma_decode_binding$SUFFIX.o
# Never leave an older shared object looking like the result of a failed build.
rm -f "$OUT" "$KERNEL_OBJ" "$BINDING_OBJ"
compile_logged kernel "$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_NWARP="$NWARP" -DMXFA_SINGLE_BUFFER="$SINGLE_BUFFER" \
  -DMXFA_V_TRANSPOSE="$V_TRANSPOSE" \
  -DMXFA_NATIVE_HALF_CONVERT="$NATIVE_HALF_CONVERT" \
  -c mma_decode_kernel.cpp -o "$KERNEL_OBJ"
compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadec$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER="$SINGLE_BUFFER" \
  -o "$BINDING_OBJ"
compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
