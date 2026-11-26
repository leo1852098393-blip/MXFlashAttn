#!/bin/bash
# Build the v2 decode kernel.
#
# The v2 kernel keeps the frozen v1 numerical contract but changes the KV
# staging path:
#   * the block-table lookup is hoisted out of the staging loop and prefetched
#     one tile ahead, so the K/V loads no longer wait on a dependent global
#     load;
#   * an optional 16-byte staging load halves the memory instruction count.
#
#   build_mma_v2.sh [suffix] [extra -D flags...]
#
# Environment:
#   MXFA_NWARP         warps per CTA                (default 2)
#   MXFA_SINGLE_BUFFER 1 = single buffer            (default 1)
#   MXFA_Q_IN_K_BUFFER 1 = keep Q inside the K buffer(default 0)
#   MXFA_V_TRANSPOSE   1 = transpose V in shared    (default 0)
#   MXFA_NATIVE_HALF_CONVERT 1 = native half conv  (default 1)
#   MXFA_V2_LOAD16     1 = 16-byte staging load     (default 0)
set -euo pipefail
export MACA_PATH=/opt/maca
SRC=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/csrc_native
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
SUFFIX=${1:-}
if (( $# > 0 )); then
  shift
fi
EXTRA_ARGS=("$@")

NWARP=${MXFA_NWARP:-2}
SINGLE_BUFFER=${MXFA_SINGLE_BUFFER:-1}
Q_IN_K=${MXFA_Q_IN_K_BUFFER:-0}
V_TRANSPOSE=${MXFA_V_TRANSPOSE:-0}
NATIVE_HALF_CONVERT=${MXFA_NATIVE_HALF_CONVERT:-1}
LOAD16=${MXFA_V2_LOAD16:-0}
PREFETCH=${MXFA_V2_PREFETCH:-1}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v2_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv2$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v2$SUFFIX.o
BINDING_OBJ=mma_decode_binding$SUFFIX.o
rm -f "$OUT" "$KERNEL_OBJ" "$BINDING_OBJ"
compile_logged kernel "$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_NWARP="$NWARP" -DMXFA_SINGLE_BUFFER="$SINGLE_BUFFER" \
  -DMXFA_V_TRANSPOSE="$V_TRANSPOSE" \
  -DMXFA_NATIVE_HALF_CONVERT="$NATIVE_HALF_CONVERT" \
  -DMXFA_Q_IN_K_BUFFER="$Q_IN_K" \
  -DMXFA_V2_LOAD16="$LOAD16" \
  -DMXFA_V2_PREFETCH="$PREFETCH" \
  -c mma_decode_kernel_v2.cpp -o "$KERNEL_OBJ"
compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadecv2$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER="$SINGLE_BUFFER" \
  -o "$BINDING_OBJ"
compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
