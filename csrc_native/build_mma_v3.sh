#!/bin/bash
# Build the v3 decode kernel.
#
# The v3 kernel keeps the frozen v1 numerical contract and the v2 page-table
# prefetch, but stages the KV tiles with the cp.async primitive the vendor
# kernel uses (__builtin_mxc_ldg_b128_bsm_predicator): one instruction copies
# 16 bytes straight from global memory into shared memory, asynchronously.
#
#   build_mma_v3.sh [suffix] [extra -D flags...]
#
# Environment:
#   MXFA_NWARP          warps per CTA                (default 3)
#   MXFA_Q_IN_K_BUFFER 1 = keep Q inside the K buffer(default 0)
#   MXFA_V_TRANSPOSE   1 = transpose V in shared    (default 0, unsupported)
#   MXFA_V3_STAGES     shared-memory pipeline depth (default 2)
set -euo pipefail
export MACA_PATH=/opt/maca
SRC=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/csrc_native
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
SUFFIX=${1:-}
if (( $# > 0 )); then
  shift
fi
EXTRA_ARGS=("$@")

NWARP=${MXFA_NWARP:-3}
Q_IN_K=${MXFA_Q_IN_K_BUFFER:-0}
V_TRANSPOSE=${MXFA_V_TRANSPOSE:-0}
NATIVE_HALF_CONVERT=${MXFA_NATIVE_HALF_CONVERT:-1}
V3_STAGES=${MXFA_V3_STAGES:-2}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v3_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv3$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v3$SUFFIX.o
BINDING_OBJ=mma_decode_binding$SUFFIX.o
rm -f "$OUT" "$KERNEL_OBJ" "$BINDING_OBJ"
compile_logged kernel "$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_NWARP="$NWARP" -DMXFA_SINGLE_BUFFER=1 \
  -DMXFA_V_TRANSPOSE="$V_TRANSPOSE" \
  -DMXFA_NATIVE_HALF_CONVERT="$NATIVE_HALF_CONVERT" \
  -DMXFA_Q_IN_K_BUFFER="$Q_IN_K" \
  -DMXFA_V3_CPASYNC=1 -DMXFA_V3_STAGES="$V3_STAGES" \
  -c mma_decode_kernel_v3.cpp -o "$KERNEL_OBJ"
compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadecv3$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER=1 \
  -o "$BINDING_OBJ"
compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
