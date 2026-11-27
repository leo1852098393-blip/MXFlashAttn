#!/bin/bash
# The whole ceiling campaign in one command, for the day the device is back.
#
#   run_ceiling_campaign.sh [tag]
#
# The order is the order of the cost.  The static screen comes first, because
# it is free: a candidate that doubles the shared memory of the merge or
# spills registers is not worth a GPU hour, and the screen says so without a
# device.  The sweep comes second, because it is the expensive part, and the
# end to end run comes last, because it is the one that needs the model and
# the worker.
#
# Every step writes its evidence under the artifacts directory, and every
# step fails loudly: a campaign that measures the wrong build is worse than
# no campaign.
set -euo pipefail

export MACA_HOME=/opt/maca
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/omni/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export PATH=/opt/conda/bin:/opt/maca/mxgpu_llvm/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONPATH=/root/mxfa_ceiling_20261126/repo

ROOT=/root/mxfa_ceiling_20261126
REPO=$ROOT/repo
CSRC=$REPO/csrc_native
ART=$ROOT/artifacts/campaign
MODEL=/mnt/moark-models/Qwen3-4B
TAG=${1:-campaign}
mkdir -p "$ART"

cd "$CSRC"

echo "=== 0. the device has to be there ==="
python - <<'PY'
import sys
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    sys.exit("no single C500 is visible; the campaign needs exactly one")
print("device:", torch.cuda.get_device_name(0))
PY

echo "=== 1. build the candidates ==="
# the champion of the cooperative merge family, and the controls
build() {
  local suffix="$1"; local warps="$2"; local groups="$3"
  MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_COMBINE_V3=1 \
    MXFA_COMBINE_V7=1 MXFA_COMBINE_V7_WARPS="$warps" \
    MXFA_COMBINE_V7_MAX_GROUPS="$groups" \
    bash build_mma_v16.sh "$suffix" -DMXFA_WARP_BARRIER=1 \
    > "$ART/build_$suffix.log" 2>&1
  test -s "mxmmadecv16$SUFFIX.so" || { echo "BUILD FAILED: $suffix"; exit 1; }
}
build _v7b8 8 0
build _v7b8g256 8 256
sha256sum mxmmadecv16_v7b8.so mxmmadecv16_v7b8g256.so | tee "$ART/build_sha256.txt"

echo "=== 1b. the merge above sixty four splits ==="
# The law of the CTA count says that one request needs 2048 CTAs to reach
# the bandwidth of the vendor, and at one request that is 256 splits.  The
# merge of v7 cannot take them: it keeps the maxima and the sums of the
# splits in sixty four shared floats.  The v17 build is the decode of the
# champion with the merge of v8, and the decode of the champion is compiled
# from the source of the champion, unchanged.
MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 \
  MXFA_COMBINE_V8_WARPS=8 MXFA_COMBINE_V8_MAX_SPLITS=256 \
  bash build_mma_v17.sh _v7b8 -DMXFA_WARP_BARRIER=1 \
  > "$ART/build_v17_v7b8.log" 2>&1
test -s mxmmadecv17_v7b8.so || { echo "BUILD FAILED: v17"; exit 1; }
sha256sum mxmmadecv17_v7b8.so | tee -a "$ART/build_sha256.txt"

echo "=== 1c. the static screen of the new merge ==="
python static_build_ledger.py --output "$ART/static_ledger_v8.json" \
  --source mma_combine_v8.cpp \
  --recipe "v8w8:MXFA_NATIVE_HALF_CONVERT=1,MXFA_COMBINE_V8_WARPS=8,MXFA_COMBINE_V8_MAX_SPLITS=256" \
  --recipe "v8w4:MXFA_NATIVE_HALF_CONVERT=1,MXFA_COMBINE_V8_WARPS=4,MXFA_COMBINE_V8_MAX_SPLITS=256"

echo "=== 2. the static screen (no device, but it is the cheap filter) ==="
python static_build_ledger.py --output "$ART/static_ledger.json" \
  --source mma_decode_kernel_v16.cpp \
  --recipe "v7b8:MXFA_V10_NOPRED=1,MXFA_V12_VFRAG_EARLY=1,MXFA_COMBINE_V7=1,MXFA_COMBINE_V7_WARPS=8" \
  --recipe "v7b8g256:MXFA_V10_NOPRED=1,MXFA_V12_VFRAG_EARLY=1,MXFA_COMBINE_V7=1,MXFA_COMBINE_V7_WARPS=8,MXFA_COMBINE_V7_MAX_GROUPS=256"

echo "=== 3. the sweep with the faithful instrument ==="
python bench_route_table.py --output "$ART/route_table_$TAG.json" \
  --so v3=mxmmadecv16_nw1.so --so v7b8=mxmmadecv16_v7b8.so \
  --batches 1 \
  --seqlens 128 512 1024 1536 2048 3072 4096 6144 8192 12288 16384 24576 32768 \
  --gq 4 8 --splits 8 16 32 64 --head-dims 128 --kv-heads 8 --page-size 16 \
  --rounds 15 --flush-mb 512 --pages scatter 2>&1 | tail -30

echo "=== 3b. the batched shapes, with the number of splits that was never probed ==="
# The cost model says that the bandwidth of the decode depends on the number
# of CTAs and on nothing else, and that the fixed cost that this
# implementation pays over the vendor is the traffic of the split partials.
# The two together say that a large batch wants FEWER splits than the sweep
# probed: at sixty four requests and a short KV the model asks for two, and
# the sweep never went below eight.  The harness needs no change for this:
# it only calls the merge when the number of splits is above one.
python bench_route_table.py --output "$ART/route_table_batched_$TAG.json" \
  --so v3=mxmmadecv16_nw1.so --so v7b8=mxmmadecv16_v7b8.so \
  --batches 8 16 32 64 \
  --seqlens 128 512 2048 8192 \
  --gq 4 8 --splits 1 2 4 8 16 32 --head-dims 128 --kv-heads 8 --page-size 16 \
  --rounds 9 --flush-mb 512 --pages scatter 2>&1 | tail -40

echo "=== 3c. the number of splits above sixty four ==="
# Only the v17 build is asked for these counts.  The merge of v7 would drop
# the splits it cannot stage and return a wrong answer that still has a
# time, so it is never asked.
python bench_route_table.py --output "$ART/route_table_ns256_$TAG.json" \
  --so v17b8=mxmmadecv17_v7b8.so \
  --batches 1 \
  --seqlens 8192 16384 24576 32768 \
  --gq 4 8 --splits 64 128 256 --head-dims 128 --kv-heads 8 --page-size 16 \
  --rounds 15 --flush-mb 512 --pages scatter 2>&1 | tail -20

echo "=== 3d. the cost model over the sweeps ==="
# The model is what turns the sweeps into the next campaign: it says which
# number of splits a shape should use, and where the sweep never looked.
python "$REPO/scripts/decode_cost_model.py" \
  --sweep "$ART/route_table_$TAG.json" \
  --sweep "$ART/route_table_batched_$TAG.json" \
  --sweep "$ART/route_table_ns256_$TAG.json" \
  --output "$ART/decode_cost_model_$TAG.json" | tail -60

echo "=== 4. the routing table of the served request ==="
V3_SHA=$(sha256sum mxmmadecv16_nw1.so | cut -d' ' -f1)
V7_SHA=$(sha256sum mxmmadecv16_v7b8.so | cut -d' ' -f1)
python "$REPO/scripts/build_graph_profile.py" \
  --sweep "$ART/route_table_$TAG.json" --output "$ART/graph_profile_$TAG.json" \
  --mode lifetime --request 512:256 --request 1024:512 \
  --request 2048:512 --request 4096:1024 \
  --so-sha256 "v3=$V3_SHA" --so-sha256 "v7b8=$V7_SHA"

echo "=== 5. the end to end run, the table deciding ==="
for REPEAT in 1 2 3; do
  python "$REPO/scripts/validate_graph_worker.py" --mode vendor --graphs \
    --capture-sizes 1,2,4 \
    --output "$ART/${TAG}_vendor_$REPEAT.json" --model "$MODEL" \
    --prompt-tokens 8128 --max-tokens 64 --max-model-len 16384 \
    > "$ART/${TAG}_vendor_$REPEAT.log" 2>&1
  unset MXFA_GRAPH_SPLITS || true
  python "$REPO/scripts/validate_graph_worker.py" --mode mma_graph --graphs \
    --capture-sizes 1,2,4 \
    --mma-mode auto --mma-so mxmmadecv16_v7b8.so \
    --graph-profile "$ART/graph_profile_$TAG.json" \
    --output "$ART/${TAG}_table_$REPEAT.json" --model "$MODEL" \
    --prompt-tokens 8128 --max-tokens 64 --max-model-len 16384 \
    --compare "$ART/${TAG}_vendor_$REPEAT.json" \
    > "$ART/${TAG}_table_$REPEAT.log" 2>&1
  sleep 15
done

echo "=== 6. the summary ==="
python3 - "$ART" "$TAG" <<'PY'
import json, pathlib, sys
art, tag = pathlib.Path(sys.argv[1]), sys.argv[2]
for repeat in (1, 2, 3):
    vendor = json.loads((art / f"{tag}_vendor_{repeat}.json").read_text())
    table = json.loads((art / f"{tag}_table_{repeat}.json").read_text())
    v = vendor.get("cached_pass_tokens_per_second")
    t = table.get("cached_pass_tokens_per_second")
    selections = {c["selection"] for c in table.get("dispatch", {}).get("combinations", [])
                  if c.get("selection")}
    print("repeat %d: vendor %.3f  table %.3f  %+.2f%%  selection=%s  identical=%s"
          % (repeat, v, t, (t / v - 1) * 100, sorted(selections),
             table.get("cached_pass_matches")))
PY
echo "CAMPAIGN DONE: $ART"
