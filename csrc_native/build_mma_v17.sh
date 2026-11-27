#!/bin/bash
# Build the v17 decode: the decode of v16 with a merge that takes more than
# sixty four splits.
#
#   build_mma_v17.sh [suffix] [extra -D flags...]
#
# The source of the decode kernel is the source of the champion, unchanged:
# the v16 source is frozen because it is the source of the measured champion
# and of the published evidence, and the v17 build must reproduce that decode
# bit for bit.  The merge of v8 is a new translation unit and the binding of
# v17 is a new binding, so nothing that is frozen is touched.
#
# The merge of v7 keeps the maxima and the sums of the splits in sixty four
# shared floats and gives one split to each lane, so a number of splits above
# sixty four silently drops the rest.  The law of the CTA count says that one
# request needs 2048 CTAs to reach the bandwidth of the vendor, and at one
# request that is 256 splits.
#
# Environment:
#   MXFA_NWARP                 warps per CTA of the decode      (default 1)
#   MXFA_COMBINE_V8_WARPS      warps of a CTA that share one group in the
#                              v8 merge                          (default 8)
#   MXFA_COMBINE_V8_MAX_SPLITS the largest number of splits the v8 merge
#                              takes                             (default 256)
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
COMBINE_V7_WARPS=${MXFA_COMBINE_V7_WARPS:-8}
COMBINE_V8_WARPS=${MXFA_COMBINE_V8_WARPS:-8}
COMBINE_V8_MAX_SPLITS=${MXFA_COMBINE_V8_MAX_SPLITS:-256}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v17_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv17$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v16$SUFFIX.o
MERGE_OBJ=mma_combine_v8$SUFFIX.o
BINDING_OBJ=mma_decode_binding_v17$SUFFIX.o
rm -f "$OUT" "$KERNEL_OBJ" "$MERGE_OBJ" "$BINDING_OBJ"

# the decode kernel of the champion, unchanged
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
  -DMXFA_V4_PREFETCH_DEPTH=1 -DMXFA_VFRAG_WIDE_PROBE=0 \
  -DMXFA_NO_QK_MMA=0 -DMXFA_NO_PV_MMA=0 -DMXFA_SWIZZLE=0 \
  -c mma_decode_kernel_v16.cpp -o "$KERNEL_OBJ"

# the merge that takes more than sixty four splits
compile_logged merge "$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_NATIVE_HALF_CONVERT=1 \
  -DMXFA_COMBINE_V8_WARPS="$COMBINE_V8_WARPS" \
  -DMXFA_COMBINE_V8_MAX_SPLITS="$COMBINE_V8_MAX_SPLITS" \
  -c mma_combine_v8.cpp -o "$MERGE_OBJ"

compile_logged binding "$MXCC" -fPIC -O2 -std=c++17 -c mma_decode_binding_v17.cpp \
  -I/opt/conda/lib/python3.10/site-packages/torch/include \
  -I/opt/conda/lib/python3.10/site-packages/torch/include/torch/csrc/api/include \
  -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxmmadecv17$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER=1 -DMXFA_V10_NOPRED="$NOPRED" \
  -o "$BINDING_OBJ"

compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$MERGE_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
echo BUILD_RC=0
