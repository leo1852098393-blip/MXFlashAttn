#!/bin/bash
# Build the v16 decode kernel (research only).
#
#   build_mma_v16.sh [suffix] [extra -D flags...]
#
# v16 is the champion v9 source with exactly one addition: the shared-memory
# throttle MXFA_SMEM_PAD_BYTES.  The throttle adds unused dynamic shared memory
# to the launch, so the number of resident CTAs per PEU drops while the
# algorithm, the addresses, the fragments and the numerical order stay exactly
# the champion's.  The output is therefore bit for bit the champion's output
# and the only variable is the occupancy.
#
# The flags below are the champion's, so `MXFA_SMEM_PAD_BYTES=0` builds the
# champion behaviour from the v16 source.
#
# Environment:
#   MXFA_NWARP          warps per CTA                 (default 1)
#   MXFA_SINGLE_BUFFER  1 = single buffer             (default 1)
#   MXFA_Q_IN_K_BUFFER  1 = keep Q inside the K buffer (default 0)
#   MXFA_V_TRANSPOSE    1 = transpose V in shared     (default 0)
#   MXFA_NATIVE_HALF_CONVERT 1 = native half conv     (default 1)
#   MXFA_V2_LOAD16      1 = 16-byte staging load      (default 1)
#   MXFA_V2_PREFETCH    1 = v2 page-table prefetch    (default 0)
#   MXFA_V4_SCALAR_PAGE 1 = scalar page ids           (default 0)
#   MXFA_V4_REGPREFETCH 1 = register software pipe    (default 1)
#   MXFA_V8_QK_INDEP    1 = independent QK accumulators (default 1)
#   MXFA_V9_QREG        1 = Q fragments straight from global (default 1)
#   MXFA_V9_WIDE_KFRAG  1 = 8-byte K fragment loads (default 1)
#   MXFA_V9_ALT_BUF      1 = alternate two shared staging buffers per warp (default 0)
#   MXFA_V10_QFRAG_LATE  1 = re-read the Q fragment per dim tile (default 0)
#   MXFA_V10_NOPRED      1 = branch-free staging (default 0)
#   MXFA_V12_VFRAG_EARLY 1 = read the V fragments before the QK products (default 0)
#   MXFA_V8_FRAG_HOIST  1 = hoist the MMA fragments    (default 1)
#   MXFA_COMBINE_V3     1 = warp-per-group split merge  (default 0)
#   MXFA_COMBINE_V3_WIDE 1 = specialise the merge for 32 and 64 splits (default 0)
#   MXFA_COMBINE_V5     1 = chunked split merge         (default 0)
#   MXFA_COMBINE_V5_CHUNK splits read per chunk in the v5 merge (default 8)
#   MXFA_COMBINE_V7     1 = cooperative split merge     (default 0)
#   MXFA_COMBINE_V7_WARPS warps of a CTA that share one group in the v7 merge (default 4)
#   MXFA_COMBINE_V7_MAX_GROUPS groups above which the v7 merge falls back to v3 (default 0 = never)
#   MXFA_CLAMP_PAGE    1 = clamp the page id to the KV cache       (default 0)
#   MXFA_SMEM_PAD_BYTES extra dynamic shared bytes per CTA (default 0)
set -euo pipefail
export MACA_PATH=/opt/maca
SRC=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/csrc_native
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
SUFFIX=${1:-}
if (( $# > 0 )); then
  shift
fi
EXTRA_ARGS=("$@")

NWARP=${MXFA_NWARP:-1}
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
COMBINE_V3_WIDE=${MXFA_COMBINE_V3_WIDE:-0}
COMBINE_V5=${MXFA_COMBINE_V5:-0}
COMBINE_V5_CHUNK=${MXFA_COMBINE_V5_CHUNK:-8}
COMBINE_V7=${MXFA_COMBINE_V7:-0}
COMBINE_V7_WARPS=${MXFA_COMBINE_V7_WARPS:-4}
COMBINE_V7_MAX_GROUPS=${MXFA_COMBINE_V7_MAX_GROUPS:-0}
COMBINE_WARPS=${MXFA_COMBINE_WARPS:-4}
CLAMP_PAGE=${MXFA_CLAMP_PAGE:-0}
SMEM_PAD=${MXFA_SMEM_PAD_BYTES:-0}
STRIDE_PAD=${MXFA_STRIDE_PAD:-16}
PREFETCH_DEPTH=${MXFA_V4_PREFETCH_DEPTH:-1}
VFRAG_WIDE_PROBE=${MXFA_VFRAG_WIDE_PROBE:-0}
NO_QK_MMA=${MXFA_NO_QK_MMA:-0}
NO_PV_MMA=${MXFA_NO_PV_MMA:-0}
SWIZZLE=${MXFA_SWIZZLE:-0}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v16_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv16$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v16$SUFFIX.o
BINDING_OBJ=mma_decode_binding_v16$SUFFIX.o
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
  -DMXFA_COMBINE_V3_WIDE=$COMBINE_V3_WIDE \
  -DMXFA_COMBINE_V5=$COMBINE_V5 \
  -DMXFA_COMBINE_V5_CHUNK=$COMBINE_V5_CHUNK \
  -DMXFA_COMBINE_V7=$COMBINE_V7 \
  -DMXFA_COMBINE_V7_WARPS=$COMBINE_V7_WARPS \
  -DMXFA_COMBINE_V7_MAX_GROUPS=$COMBINE_V7_MAX_GROUPS \
  -DMXFA_COMBINE_WARPS=$COMBINE_WARPS \
  -DMXFA_CLAMP_PAGE=$CLAMP_PAGE \
  -DMXFA_SMEM_PAD_BYTES=$SMEM_PAD \
  -DMXFA_STRIDE_PAD=$STRIDE_PAD \
  -DMXFA_V4_PREFETCH_DEPTH=$PREFETCH_DEPTH \
  -DMXFA_VFRAG_WIDE_PROBE=$VFRAG_WIDE_PROBE \
  -DMXFA_NO_QK_MMA=$NO_QK_MMA \
  -DMXFA_NO_PV_MMA=$NO_PV_MMA \
  -DMXFA_SWIZZLE=$SWIZZLE \
  -c mma_decode_kernel_v16.cpp -o "$KERNEL_OBJ"
compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadecv16$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER="$SINGLE_BUFFER" \
  -DMXFA_V10_NOPRED=$NOPRED \
  -o "$BINDING_OBJ"
compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
