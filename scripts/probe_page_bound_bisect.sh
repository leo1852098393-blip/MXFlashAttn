#!/bin/bash
# Bisect the batch above one fault at the operator level.
#
# The end to end run crashed at a batch of eight inside the decode kernel.
# This script calls the same kernel with the same numbers, but changes one
# argument at a time, so the fault can be pinned to a single argument:
#
#   A  the batch of one, the block table as the operator bench builds it
#   B  the batch of eight, the block table as the operator bench builds it
#   C  the batch of eight, a block table whose rows are as long as the pool
#      allows, the way the service passes it, with zeros in the unused slots
#   D  the batch of eight, the same rows with the page ids of a dead request
#      in the unused slots
#   E  the batch of eight, the same rows, the lengths ragged
#
# Every variant runs in its own process, because an illegal access poisons
# the context of the process it happened in.
set -uo pipefail

export MACA_HOME=/opt/maca
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/omni/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export PATH=/opt/conda/bin:/opt/maca/mxgpu_llvm/bin:/usr/local/bin:/usr/bin:/bin

ROOT=${MXFA_REMOTE_ROOT:-/root/mxfa_ceiling_20261126}
export PYTHONPATH=$ROOT/repo
export MXFA_NATIVE_DIR=$ROOT/repo/csrc_native

PROBE=$ROOT/repo/scripts/probe_service_shape.py
SO=${MXFA_SO:-mxmmadecv19_swz.so}
export MXFA_SO="$SO"

run_one() {
  local label="$1"; shift
  echo "--- $label ---"
  date
  env "$@" python "$PROBE" --variant 1 2>&1 | grep -E "PROBE_RESULT|illegal|Error|error|Traceback" | head -8
  echo "rc=$?"
  date
}

echo "=== the fault at the operator level ==="
echo "build: $SO"
date

# A: one request, the tight block table of the operator bench
run_one "A  batch 1,  tight rows,  zeros" \
  MXFA_BATCH=1 MXFA_SPLITS=52 MXFA_BT_STRIDE=512 MXFA_SENTINEL=zeros

# B: eight requests, the tight block table of the operator bench
run_one "B  batch 8,  tight rows,  zeros" \
  MXFA_BATCH=8 MXFA_SPLITS=48 MXFA_BT_STRIDE=512 MXFA_SENTINEL=zeros

# C: eight requests, the rows as long as the pool allows, zeros in the tail
run_one "C  batch 8,  wide rows,   zeros" \
  MXFA_BATCH=8 MXFA_SPLITS=48 MXFA_BT_STRIDE=1024 MXFA_SENTINEL=zeros

# D: eight requests, the rows as long as the pool allows, dead page ids
run_one "D  batch 8,  wide rows,   stale ids" \
  MXFA_BATCH=8 MXFA_SPLITS=48 MXFA_BT_STRIDE=1024 MXFA_SENTINEL=stale

# E: eight requests, dead page ids, ragged lengths
run_one "E  batch 8,  wide rows,   stale ids, ragged" \
  MXFA_BATCH=8 MXFA_SPLITS=48 MXFA_BT_STRIDE=1024 MXFA_SENTINEL=stale MXFA_RAGGED=1

# F: the same as D, but the lengths are uniform
run_one "F  batch 8,  wide rows,   stale ids, uniform" \
  MXFA_BATCH=8 MXFA_SPLITS=48 MXFA_BT_STRIDE=1024 MXFA_SENTINEL=stale MXFA_RAGGED=0

# G: the same as D, but the split count is one, so there is no scratch and
#    no merge: the fault is then in the decode alone
run_one "G  batch 8,  wide rows,   stale ids, one split" \
  MXFA_BATCH=8 MXFA_SPLITS=1 MXFA_BT_STRIDE=1024 MXFA_SENTINEL=stale

echo "=== the same sweep with the champion build, to see whether the fault is
   in the swizzle or in the kernel that the swizzle only reshapes ==="
export MXFA_SO=mxmmadecv17_v7b8.so
run_one "H  build v17, batch 8, wide rows, stale ids" \
  MXFA_BATCH=8 MXFA_SPLITS=48 MXFA_BT_STRIDE=1024 MXFA_SENTINEL=stale

echo "PROBE_BISECT DONE"
