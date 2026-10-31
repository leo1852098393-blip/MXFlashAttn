#!/bin/bash
# Build the standalone MACA Runtime resource/occupancy probe.
set -euo pipefail

export MACA_PATH=/opt/maca
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
OUT="$SCRIPT_DIR/mxfa_mma_resource_probe.so"
OBJ="$SCRIPT_DIR/mma_resource_probe.o"

rm -f "$OUT" "$OBJ"
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  -c "$SCRIPT_DIR/mma_resource_probe.cpp" -o "$OBJ"
"$MXCC" -shared -fPIC "$OBJ" -o "$OUT"

test -s "$OUT"
ls -la "$OUT"
echo BUILD_RC=0
