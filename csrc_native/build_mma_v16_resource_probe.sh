#!/bin/bash
# Build one standalone MACA Runtime resource/occupancy probe.
#   build_mma_v16_resource_probe.sh [suffix] [extra -D flags...]
set -euo pipefail

export MACA_PATH=/opt/maca
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
SUFFIX=${1:-}
if (( $# > 0 )); then
  shift
fi
EXTRA_ARGS=("$@")
OUT="$SCRIPT_DIR/mxfa_mma_resource_probe${SUFFIX}.so"
OBJ="$SCRIPT_DIR/mma_resource_probe${SUFFIX}.o"

rm -f "$OUT" "$OBJ"
"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 \
  "${EXTRA_ARGS[@]}" \
  -c "$SCRIPT_DIR/mma_resource_probe.cpp" -o "$OBJ"
"$MXCC" -shared -fPIC "$OBJ" -o "$OUT"

test -s "$OUT"
ls -la "$OUT"
echo BUILD_RC=0
