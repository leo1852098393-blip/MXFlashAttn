#!/bin/bash
# Build W1/W2/W3 controls with the frozen W4 candidate's other settings.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

for nwarp in 1 2 3; do
  suffix="_w${nwarp}sbwbnh"
  MXFA_NWARP="$nwarp" \
  MXFA_SINGLE_BUFFER=1 \
  MXFA_V_TRANSPOSE=0 \
  MXFA_NATIVE_HALF_CONVERT=1 \
  bash "$SCRIPT_DIR/build_mma_decode.sh" "$suffix" \
    -DMXFA_WARP_BARRIER=1 \
    -DMXFA_Q_IN_K_BUFFER=0 \
    -DMXFA_STRIDE_PAD=16

  bash "$SCRIPT_DIR/build_mma_v16_resource_probe.sh" "$suffix" \
    -DMXFA_NWARP="$nwarp" \
    -DMXFA_SINGLE_BUFFER=1 \
    -DMXFA_V_TRANSPOSE=0 \
    -DMXFA_NATIVE_HALF_CONVERT=1 \
    -DMXFA_WARP_BARRIER=1 \
    -DMXFA_Q_IN_K_BUFFER=0 \
    -DMXFA_STRIDE_PAD=16
done

sha256sum \
  "$SCRIPT_DIR/mxmmadec_w1sbwbnh.so" \
  "$SCRIPT_DIR/mxmmadec_w2sbwbnh.so" \
  "$SCRIPT_DIR/mxmmadec_w3sbwbnh.so" \
  "$SCRIPT_DIR/mxfa_mma_resource_probe_w1sbwbnh.so" \
  "$SCRIPT_DIR/mxfa_mma_resource_probe_w2sbwbnh.so" \
  "$SCRIPT_DIR/mxfa_mma_resource_probe_w3sbwbnh.so"
