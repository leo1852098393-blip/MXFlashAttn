#!/bin/bash
# Build the v19 decode: the champion with the swizzled layout, or with a
# different number of warps per CTA.
#
#   build_mma_v19.sh [suffix] [extra -D flags...]
#
# The source of the decode kernel is the source of the champion, unchanged:
# the v16 source is frozen because it is the source of the measured champion
# and of the published evidence, and this build must reproduce that decode bit
# for bit.  The merge is the merge of v8, so the only thing this build changes
# is the layout of the shared memory of the decode.
#
# Why this build exists: the champion keeps seven CTAs per AP alive, because
# the shared stride of 128 puts four lanes on every bank of the K read.  The
# swizzled layout removes the conflict without the padding and admits eight
# CTAs per AP.  In the serving regime that is worth about one percent, because
# there the kernel is bandwidth bound.  In the single request regime it is not
# bandwidth bound: the grid is one wave, the wave holds 728 CTAs, and the
# count that fills it is 88 - the count the table uses.  With eight CTAs per
# AP the wave holds 832 CTAs and the count that fills it is 104.
#
# Environment:
#   MXFA_NWARP                 warps per CTA of the decode      (default 1)
#   MXFA_SWIZZLE               the swizzled layout, 0 or 1       (default 1)
#   MXFA_V4_PREFETCH_DEPTH     the tiles in flight per warp      (default 1)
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
NOPRED=${MXFA_V10_NOPRED:-1}
VFRAG_EARLY=${MXFA_V12_VFRAG_EARLY:-1}
SWIZZLE=${MXFA_SWIZZLE:-1}
PREFETCH_DEPTH=${MXFA_V4_PREFETCH_DEPTH:-1}
COMBINE_V7_WARPS=${MXFA_COMBINE_V7_WARPS:-8}
COMBINE_V8_WARPS=${MXFA_COMBINE_V8_WARPS:-8}
COMBINE_V8_MAX_SPLITS=${MXFA_COMBINE_V8_MAX_SPLITS:-256}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v19_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv19$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v19$SUFFIX.o
MERGE_OBJ=mma_combine_v8$SUFFIX.o
BINDING_OBJ=mma_decode_binding_v19$SUFFIX.o
rm -f "$OUT" "$KERNEL_OBJ" "$MERGE_OBJ" "$BINDING_OBJ"

# the decode kernel of the champion, with the swizzle as a switch
compile_logged kernel "$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_NWARP="$NWARP" -DMXFA_SINGLE_BUFFER=1 \
  -DMXFA_V_TRANSPOSE=0 -DMXFA_NATIVE_HALF_CONVERT=1 -DMXFA_Q_IN_K_BUFFER=0 \
  -DMXFA_V2_LOAD16=1 -DMXFA_V2_PREFETCH=0 -DMXFA_V4_SCALAR_PAGE=0 \
  -DMXFA_V4_REGPREFETCH=1 -DMXFA_V8_QK_INDEP=1 -DMXFA_V8_FRAG_HOIST=1 \
  -DMXFA_V9_QREG=1 -DMXFA_V9_WIDE_KFRAG=1 -DMXFA_V9_ALT_BUF=0 \
  -DMXFA_V10_QFRAG_LATE=0 -DMXFA_V10_NOPRED="$NOPRED" \
  -DMXFA_V12_VFRAG_EARLY="$VFRAG_EARLY" \
  -DMXFA_COMBINE_V3=1 -DMXFA_COMBINE_V3_WIDE=0 -DMXFA_COMBINE_V5=0 \
  -DMXFA_COMBINE_V7=1 -DMXFA_COMBINE_V7_WARPS="$COMBINE_V7_WARPS" \
  -DMXFA_COMBINE_V7_MAX_GROUPS=0 -DMXFA_COMBINE_WARPS=4 \
  -DMXFA_CLAMP_PAGE=0 -DMXFA_SMEM_PAD_BYTES=0 -DMXFA_STRIDE_PAD=16 \
  -DMXFA_V4_PREFETCH_DEPTH="$PREFETCH_DEPTH" -DMXFA_VFRAG_WIDE_PROBE=0 \
  -DMXFA_NO_QK_MMA=0 -DMXFA_NO_PV_MMA=0 -DMXFA_SWIZZLE="$SWIZZLE" \
  -c mma_decode_kernel_v16.cpp -o "$KERNEL_OBJ"

# the merge of v8, the merge of the champion
compile_logged merge "$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_NATIVE_HALF_CONVERT=1 \
  -DMXFA_COMBINE_V8_WARPS="$COMBINE_V8_WARPS" \
  -DMXFA_COMBINE_V8_MAX_SPLITS="$COMBINE_V8_MAX_SPLITS" \
  -c mma_combine_v8.cpp -o "$MERGE_OBJ"

compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding_v17.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadecv19$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER=1 -DMXFA_V10_NOPRED="$NOPRED" \
  -o "$BINDING_OBJ"

compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$MERGE_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
