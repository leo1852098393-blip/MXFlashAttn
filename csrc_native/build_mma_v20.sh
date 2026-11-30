#!/bin/bash
# Build the v20 decode: the champion of the campaign with one bound changed.
#
#   build_mma_v20.sh [suffix] [extra -D flags...]
#
# The source of the decode kernel is the source of the champion, with one
# bound:  the index of a page id is bounded by the number of pages of the
# sequence and not by the stride of the row of the block table.  The v16
# source is frozen, so the v20 source is written out of it by
# make_v20_source.py, and this build compiles that file.  The flags are the
# flags of the champion (build_mma_v19.sh), so the two shared objects differ
# in that bound and in nothing else.
#
# Why the bound:  a service hands the decode a block table whose rows are as
# long as the pool allows, and only the first pages of a row belong to the
# request that owns it.  The prologue of a split reads the page ids of the
# tile it stages before it knows whether the split has any tile at all, and a
# split count above one cuts a sequence into slices that do not divide it, so
# the last slices start past the end of the sequence.  Their prologue reads a
# page id of a request that is gone, turns it into an address, and the read
# faults:  the engine dies with an illegal memory access.
#
# The bound does not touch the value of the page id, so the kernel does not
# gain the dependency on the load that the pool clamp (MXFA_CLAMP_PAGE)
# costs:  that clamp was measured at +34 % at a batch of sixty four and
# +27 % at a batch of one, and it was rejected.  In the geometry of the
# operator bench the bound is the identity, because the bench builds the rows
# of its block table exactly as long as the sequence needs.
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
WARP_BARRIER=${MXFA_WARP_BARRIER:-1}
COMBINE_V7_WARPS=${MXFA_COMBINE_V7_WARPS:-8}
COMBINE_V8_WARPS=${MXFA_COMBINE_V8_WARPS:-8}
COMBINE_V8_MAX_SPLITS=${MXFA_COMBINE_V8_MAX_SPLITS:-256}

compile_logged() {
  local label="$1"
  shift
  local log="/tmp/mxfa_v20_${label}_$$.log"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    rm -f "$log"
    return 1
  fi
  rm -f "$log"
}

cd "$SRC" || exit 1
OUT=mxmmadecv20$SUFFIX.so
KERNEL_OBJ=mma_decode_kernel_v20$SUFFIX.o
MERGE_OBJ=mma_combine_v8$SUFFIX.o
BINDING_OBJ=mma_decode_binding_v20$SUFFIX.o
rm -f "$OUT" "$KERNEL_OBJ" "$MERGE_OBJ" "$BINDING_OBJ"

# the decode kernel of the champion, with the bound of the page id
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
  -DMXFA_WARP_BARRIER="$WARP_BARRIER" \
  -c mma_decode_kernel_v20.cpp -o "$KERNEL_OBJ"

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
  -DTORCH_EXTENSION_NAME=mxmmadecv20$SUFFIX -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 \
  -DMXFA_SINGLE_BUFFER=1 -DMXFA_V10_NOPRED="$NOPRED" \
  -o "$BINDING_OBJ"

compile_logged link "$MXCC" -shared -fPIC "$KERNEL_OBJ" "$MERGE_OBJ" "$BINDING_OBJ" \
  -L/opt/conda/lib/python3.10/site-packages/torch/lib -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
  -o "$OUT"
test -s "$OUT"
ls -la $OUT
sha256sum "$OUT"
echo BUILD_RC=0
