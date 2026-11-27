#!/bin/bash
# Build the v15 decode kernel (the rejected split-merge variants).
#
#   build_mma_v15.sh [suffix] [extra -D flags...]
#
# v8 is v4 plus two switchable changes to the arithmetic:
#   * MXFA_V8_QK_INDEP=1  : one accumulator per dim tile for the QK product,
#                          so the eight MMAs over the head dimension are
#                          independent instead of one serial chain;
#   * MXFA_V8_FRAG_HOIST=1: every K and V fragment is read before the first
#                          MMA of its group runs.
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
#   MXFA_V8_QK_INDEP    1 = independent QK accumulators (default 1)
#   MXFA_V9_QREG        1 = Q fragments straight from global, no shared Q tile (default 1)
#   MXFA_V9_WIDE_KFRAG  1 = 8-byte K fragment loads (default 1)
#   MXFA_V9_ALT_BUF      1 = alternate two shared staging buffers per warp, needs MXFA_SINGLE_BUFFER=0 (default 0)
#   MXFA_V10_QFRAG_LATE  1 = re-read the Q fragment per dim tile (default 0)
#   MXFA_V10_NOPRED      1 = branch-free staging, needs a page size of at least 16 keys (default 0)
#   MXFA_V12_VFRAG_EARLY 1 = read the V fragments before the QK products (default 0)
#   MXFA_V8_FRAG_HOIST  1 = hoist the MMA fragments     (default 1)
#   MXFA_COMBINE_V3     1 = warp-per-group split merge  (default 0)
#   MXFA_COMBINE_V4     1 = read the split partials in chunks of sixteen (default 0)
#   MXFA_FUSED_MERGE    1 = the last CTA of a group merges the splits itself (default 0)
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
QK_INDEP=${MXFA_V8_QK_INDEP:-1}
QREG=${MXFA_V9_QREG:-1}
WIDE_KFRAG=${MXFA_V9_WIDE_KFRAG:-1}
ALT_BUF=${MXFA_V9_ALT_BUF:-0}
QFRAG_LATE=${MXFA_V10_QFRAG_LATE:-0}
NOPRED=${MXFA_V10_NOPRED:-0}
VFRAG_EARLY=${MXFA_V12_VFRAG_EARLY:-0}
FRAG_HOIST=${MXFA_V8_FRAG_HOIST:-1}
COMBINE_V3=${MXFA_COMBINE_V3:-0}
COMBINE_V4=${MXFA_COMBINE_V4:-0}
FUSED_MERGE=${MXFA_FUSED_MERGE:-0}
FUSED_MERGE_PROBE=${MXFA_FUSED_MERGE_PROBE:-0}
FUSED_MERGE_NOMEMSET=${MXFA_FUSED_MERGE_NOMEMSET:-0}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v9_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv15$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v15$SUFFIX.o
BINDING_OBJ=mma_decode_binding_v15$SUFFIX.o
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
  -DMXFA_V8_QK_INDEP="$QK_INDEP" \
  -DMXFA_V8_FRAG_HOIST="$FRAG_HOIST" \
  -DMXFA_V9_QREG="$QREG" \
  -DMXFA_V9_WIDE_KFRAG="$WIDE_KFRAG" \
  -DMXFA_V9_ALT_BUF="$ALT_BUF" \
  -DMXFA_V10_QFRAG_LATE="$QFRAG_LATE" \
  -DMXFA_V10_NOPRED=$NOPRED \
  -DMXFA_V12_VFRAG_EARLY=$VFRAG_EARLY \
  -DMXFA_COMBINE_V3=$COMBINE_V3 \
  -DMXFA_COMBINE_V4=$COMBINE_V4 \
  -DMXFA_FUSED_MERGE=$FUSED_MERGE \
  -DMXFA_FUSED_MERGE_PROBE=$FUSED_MERGE_PROBE \
  -DMXFA_FUSED_MERGE_NOMEMSET=$FUSED_MERGE_NOMEMSET \
  -c mma_decode_kernel_v15.cpp -o "$KERNEL_OBJ"
compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadecv15$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER="$SINGLE_BUFFER" \
  -DMXFA_V10_NOPRED=$NOPRED \
  -o "$BINDING_OBJ"
compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
