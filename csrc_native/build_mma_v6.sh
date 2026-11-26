#!/bin/bash
# Build the v6 decode kernel.
#
#   build_mma_v6.sh [suffix] [extra -D flags...]
#
# v6 keeps the arithmetic of v4 and stages the KV tiles with the bulk copy
# from global memory into shared memory (__builtin_mxc_ldg_b128_bsm_predicator)
# plus a counted wait (__builtin_mxc_arrive_gvmcnt).
#
# Environment:
#   MXFA_NWARP            warps per CTA              (default 3)
#   MXFA_V6_STAGES        shared stages per warp     (default 1)
#   MXFA_V6_SCALAR_PAGE   1 = page ids in registers  (default 1)
#   MXFA_NATIVE_HALF_CONVERT 1 = native half conv   (default 1)
#   MXFA_STRIDE_PAD       shared row padding         (default 16)
#
# The two knobs that matter:
#   MXFA_V6_STAGES=1 keeps the shared-memory footprint (and the occupancy) of
#   v4 while removing the staging registers and the shared-memory stores.
#   MXFA_V6_SCALAR_PAGE=1 removes the dependent block-table load from the
#   address computation; v4 measured the same trick to be a pessimisation
#   because it paid six vector registers, which v6 no longer spends.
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
STAGES=${MXFA_V6_STAGES:-1}
SCALAR_PAGE=${MXFA_V6_SCALAR_PAGE:-1}
NATIVE_HALF_CONVERT=${MXFA_NATIVE_HALF_CONVERT:-1}
STRIDE_PAD=${MXFA_STRIDE_PAD:-16}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v6_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv6$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v6$SUFFIX.o
BINDING_OBJ=mma_decode_binding_v6$SUFFIX.o
rm -f "$OUT" "$KERNEL_OBJ" "$BINDING_OBJ"
compile_logged kernel "$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_NWARP="$NWARP" -DMXFA_V6_STAGES="$STAGES" \
  -DMXFA_V6_SCALAR_PAGE="$SCALAR_PAGE" \
  -DMXFA_NATIVE_HALF_CONVERT="$NATIVE_HALF_CONVERT" \
  -DMXFA_STRIDE_PAD="$STRIDE_PAD" \
  -c mma_decode_kernel_v6.cpp -o "$KERNEL_OBJ"
compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadecv6$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -o "$BINDING_OBJ"
compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
