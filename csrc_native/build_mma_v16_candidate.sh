#!/bin/bash
# Reproduce the v1.6 C500 MMA decode candidate selected by the 2026-10-31 sweep.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

MXFA_NWARP=4 \
MXFA_SINGLE_BUFFER=1 \
MXFA_V_TRANSPOSE=0 \
MXFA_NATIVE_HALF_CONVERT=1 \
bash "$SCRIPT_DIR/build_mma_decode.sh" _w4sbwbnh \
  -DMXFA_WARP_BARRIER=1 "$@"
