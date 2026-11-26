#!/bin/bash
# Build the v4 decode kernel.
#
#   build_mma_v4.sh [suffix] [extra -D flags...]
#
# v4 keeps the v2b staging (16-byte loads, no page-table prefetch) and adds
#   * MXFA_V4_SCALAR_PAGE=1  : the page ids of a key tile live in two scalar
#     registers, so the staging loop needs neither an integer division nor a
#     dependent block-table load per element;
#   * MXFA_V4_REGPREFETCH=1  : the loads of the next tile are issued before the
#     MMA of the current one, and published into the shared buffer afterwards.
#
# Environment:
#   MXFA_NWARP          warps per CTA                 (default 3)
#   MXFA_SINGLE_BUFFER  1 = single buffer             (default 1)
#   MXFA_Q_IN_K_BUFFER  1 = keep Q inside the K buffer (default 0)
#   MXFA_V_TRANSPOSE    1 = transpose V in shared     (default 0)
#   MXFA_NATIVE_HALF_CONVERT 1 = native half conv     (default 1)
#   MXFA_V2_LOAD16      1 = 16-byte staging load      (default 1)
#   MXFA_V2_PREFETCH    1 = v2 page-table prefetch    (default 0)
#   MXFA_V4_SCALAR_PAGE 1 = scalar page ids           (default 0)
#   MXFA_V4_REGPREFETCH 1 = register software pipe    (default 1)
#
# The scalar page ids are measured to be a pessimisation on this architecture:
# they keep six page-id scalars alive across the pipeline, which costs 6 vector
# registers and one warp of occupancy (7 -> 6 warps/PEU) on head_dim 128.  The
# default is therefore 0.  See docs/V1_6_CEILING_V4_20261127.md section 2.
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
SINGLE_BUFFER=${MXFA_SINGLE_BUFFER:-1}
Q_IN_K=${MXFA_Q_IN_K_BUFFER:-0}
V_TRANSPOSE=${MXFA_V_TRANSPOSE:-0}
NATIVE_HALF_CONVERT=${MXFA_NATIVE_HALF_CONVERT:-1}
LOAD16=${MXFA_V2_LOAD16:-1}
PREFETCH=${MXFA_V2_PREFETCH:-0}
SCALAR_PAGE=${MXFA_V4_SCALAR_PAGE:-0}
REGPREFETCH=${MXFA_V4_REGPREFETCH:-1}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v4_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv4$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v4$SUFFIX.o
BINDING_OBJ=mma_decode_binding$SUFFIX.o
rm -f "$OUT" "$KERNEL_OBJ" "$BINDING_OBJ"
compile_logged kernel "$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_NWARP="$NWARP" -DMXFA_SINGLE_BUFFER="$SINGLE_BUFFER" \
  -DMXFA_V_TRANSPOSE="$V_TRANSPOSE" \
  -DMXFA_NATIVE_HALF_CONVERT="$NATIVE_HALF_CONVERT" \
  -DMXFA_Q_IN_K_BUFFER="$Q_IN_K" \
  -DMXFA_V2_LOAD16="$LOAD16" \
  -DMXFA_V2_PREFETCH="$PREFETCH" \
  -DMXFA_V4_SCALAR_PAGE="$SCALAR_PAGE" \
  -DMXFA_V4_REGPREFETCH="$REGPREFETCH" \
  -c mma_decode_kernel_v4.cpp -o "$KERNEL_OBJ"
compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadecv4$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER="$SINGLE_BUFFER" \
  -o "$BINDING_OBJ"
compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
