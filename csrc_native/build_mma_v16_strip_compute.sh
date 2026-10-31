#!/bin/bash
# Build the v1.6 W4 candidate as a research-only load/staging diagnostic.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

MXFA_NWARP=4 \
MXFA_SINGLE_BUFFER=1 \
MXFA_V_TRANSPOSE=0 \
MXFA_NATIVE_HALF_CONVERT=1 \
bash "$SCRIPT_DIR/build_mma_decode.sh" _w4sbwbnh_strip \
  -DMXFA_WARP_BARRIER=1 \
  -DMXFA_STRIP_COMPUTE=1 \
  "$@"
