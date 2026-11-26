#!/bin/bash
# Build the v2b decode candidates (16-byte staging load, page-table prefetch off).
#
#   build_mma_v16_v2b.sh <nwarp> [suffix]
#
# Why these settings:
#   * MXFA_V2_LOAD16=1 halves the number of global load instructions per staged
#     tile (32 -> 8 per thread) and was worth 1.325x (head_dim 128, 3 warps) and
#     1.429x (head_dim 64, 2 warps) over the frozen W3 candidate on the
#     memory-bound shapes of the v1.6 ceiling probe.
#   * MXFA_V2_PREFETCH=0 because the v2 page-table prefetch measures 0.882x /
#     0.891x on its own: it indexes a small local array with a runtime index,
#     which the compiler cannot keep in registers.
#   * MXFA_STRIDE_PAD=16 because the macro sweep showed pad 16 beats pad 0 at
#     every warp count.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

NWARP=${1:-3}
SUFFIX=${2:-"_v2b_n${NWARP}_p16_l16"}

MXFA_NWARP="$NWARP" \
MXFA_SINGLE_BUFFER=1 \
MXFA_Q_IN_K_BUFFER=0 \
MXFA_V_TRANSPOSE=0 \
MXFA_NATIVE_HALF_CONVERT=1 \
MXFA_V2_LOAD16=1 \
MXFA_V2_PREFETCH=0 \
bash "$SCRIPT_DIR/build_mma_v2.sh" "$SUFFIX" \
  -DMXFA_WARP_BARRIER=1 \
  -DMXFA_STRIDE_PAD=16

sha256sum "$SCRIPT_DIR/mxmmadecv2${SUFFIX}.so"
