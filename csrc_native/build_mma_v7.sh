#!/bin/bash
# Build the v7 decode kernel.
#
#   build_mma_v7.sh [suffix] [extra -D flags...]
#
# Environment:
#   MXFA_NWARP         warps per CTA                 (default 3)
#   MXFA_V7_UNIT       halves per copy unit: 8 -> 16 B copy, 4 -> 8 B copy
#   MXFA_V7_STAGES     tiles in flight per warp      (default 2)
#
# v7 stages the KV tiles with the bulk copy (global -> shared, no register
# round trip) into a tile without row padding whose unit index is XORed with
# the row index.  See docs/C500_BSM_COPY_SEMANTICS_20261127.md for the
# measured contract of the copy and docs/C500_VENDOR_FA2_AND_OCCUPANCY_20261127.md
# for the measurements that motivated the change.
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
UNIT=${MXFA_V7_UNIT:-8}
STAGES=${MXFA_V7_STAGES:-2}
STAGING=${MXFA_V7_STAGING:-0}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v7_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv7$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v7$SUFFIX.o
BINDING_OBJ=mma_decode_binding_v7$SUFFIX.o
rm -f "$OUT" "$KERNEL_OBJ" "$BINDING_OBJ"
compile_logged kernel "$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_NWARP="$NWARP" -DMXFA_V7_UNIT="$UNIT" \
  -DMXFA_V7_STAGES="$STAGES" -DMXFA_V7_STAGING="$STAGING" \
  -c mma_decode_kernel_v7.cpp -o "$KERNEL_OBJ"
compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadecv7$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -o "$BINDING_OBJ"
compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
