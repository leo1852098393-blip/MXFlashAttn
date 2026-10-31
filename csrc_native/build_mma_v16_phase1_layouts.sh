#!/bin/bash
# Build isolated W4 layout experiments without replacing the frozen candidate.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

build_decode() {
  local suffix="$1"
  shift
  MXFA_NWARP=4 \
  MXFA_SINGLE_BUFFER=1 \
  MXFA_V_TRANSPOSE=0 \
  MXFA_NATIVE_HALF_CONVERT=1 \
  bash "$SCRIPT_DIR/build_mma_decode.sh" "$suffix" \
    -DMXFA_WARP_BARRIER=1 "$@"
}

build_probe() {
  local suffix="$1"
  shift
  bash "$SCRIPT_DIR/build_mma_v16_resource_probe.sh" "$suffix" \
    -DMXFA_NWARP=4 \
    -DMXFA_SINGLE_BUFFER=1 \
    -DMXFA_V_TRANSPOSE=0 \
    -DMXFA_NATIVE_HALF_CONVERT=1 \
    -DMXFA_WARP_BARRIER=1 \
    "$@"
}

build_decode _w4sbwbnh_qreuse \
  -DMXFA_Q_IN_K_BUFFER=1 \
  -DMXFA_STRIDE_PAD=16
build_decode _w4sbwbnh_stride0 \
  -DMXFA_Q_IN_K_BUFFER=0 \
  -DMXFA_STRIDE_PAD=0
build_decode _w4sbwbnh_qreuse_stride0 \
  -DMXFA_Q_IN_K_BUFFER=1 \
  -DMXFA_STRIDE_PAD=0

build_probe _w4sbwbnh \
  -DMXFA_Q_IN_K_BUFFER=0 \
  -DMXFA_STRIDE_PAD=16
build_probe _w4sbwbnh_qreuse \
  -DMXFA_Q_IN_K_BUFFER=1 \
  -DMXFA_STRIDE_PAD=16
build_probe _w4sbwbnh_stride0 \
  -DMXFA_Q_IN_K_BUFFER=0 \
  -DMXFA_STRIDE_PAD=0
build_probe _w4sbwbnh_qreuse_stride0 \
  -DMXFA_Q_IN_K_BUFFER=1 \
  -DMXFA_STRIDE_PAD=0

sha256sum \
  "$SCRIPT_DIR/mxmmadec_w4sbwbnh_qreuse.so" \
  "$SCRIPT_DIR/mxmmadec_w4sbwbnh_stride0.so" \
  "$SCRIPT_DIR/mxmmadec_w4sbwbnh_qreuse_stride0.so" \
  "$SCRIPT_DIR/mxfa_mma_resource_probe_w4sbwbnh.so" \
  "$SCRIPT_DIR/mxfa_mma_resource_probe_w4sbwbnh_qreuse.so" \
  "$SCRIPT_DIR/mxfa_mma_resource_probe_w4sbwbnh_stride0.so" \
  "$SCRIPT_DIR/mxfa_mma_resource_probe_w4sbwbnh_qreuse_stride0.so"
