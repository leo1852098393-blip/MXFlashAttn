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
ROOT=${MXFA_REMOTE_ROOT:-/root/mxfa_ceiling_20261126}
export PYTHONPATH=$ROOT/repo

REPO=$ROOT/repo
CSRC=$REPO/csrc_native
ART=$ROOT/artifacts/campaign
MODEL=${MXFA_MODEL:-/mnt/moark-models/Qwen3-4B}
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

echo "=== 0b. the rest of the instance ==="
# The three things the campaign needs and cannot build: the model, the
# compiler, and the room for the artifacts.  A failure here is cheap; the
# same failure in step 5 costs the whole run.
echo "-- compiler --"
/opt/maca/mxgpu_llvm/bin/mxcc --version 2>&1 | head -2 || true
echo "-- model --"
if [ -d "$MODEL" ]; then
  echo "  present: $MODEL"
  ls -1 "$MODEL" | head -5
else
  echo "  MISSING: $MODEL"
  echo "  set MXFA_MODEL to the path of the model on this instance."
  exit 1
fi
echo "-- room --"
df -h "$ROOT" | tail -1
echo "-- toolchain --"
python -c "import torch,sys; print('  torch', torch.__version__); print('  python', sys.version.split()[0])"

# The card decides two things, and both are read from the card rather than
# assumed.  The weights of Qwen3-4B take 7.56 GiB and the profiling of the
# activations takes about 2.1 GiB more (both measured on the 64G card), so the
# engine keeps the rest for the KV cache, and the engine only starts if the
# KV cache can hold one request of max_model_len tokens.
#
#   card      budget (0.80)   weights+profiling   KV cache      tokens
#   64 GiB    51.2 GiB       9.7 GiB              41.5 GiB      302400
#   32 GiB    25.6 GiB       9.7 GiB              15.9 GiB      116000
#   16 GiB    12.8 GiB       9.7 GiB               3.1 GiB       22800
#
# One request of 16384 tokens needs 2.25 GiB of KV cache, so every card above
# holds it; the 16 GiB card gets a shorter context to leave room for the
# activation peak, which is the one term that is not known before it is
# measured.  The sweep needs about 3 GiB whatever the card is.
TOTAL_GIB=$(python -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / 2**30))" 2>/dev/null || echo 0)
GMU=0.80
MAXLEN=16384
echo "-- card --"
if [ "$TOTAL_GIB" -eq 0 ]; then
  echo "  no card is visible; the campaign cannot run"
  exit 1
fi
echo "  total VRAM: ${TOTAL_GIB} GiB"
if [ "$TOTAL_GIB" -lt 24 ]; then
  MAXLEN=12288
  echo "  a small card: the context of one request is shortened to ${MAXLEN} tokens"
  echo "  so that the KV cache still fits under the activation peak of the engine."
fi

echo "=== 0c. is this the same die as the one the laws were measured on ==="
# The three laws of the ceiling session are absolute constants of the card: a
# fixed cost of 53.08 us and a bandwidth of 1488 GB/s for the vendor, a
# bandwidth that depends only on the number of CTAs for us.  They were measured
# on the 64G card.  A smaller card with the same HBM keeps them; a different
# memory system changes them, and then the campaign has to refit them from its
# own data.  Two minutes here tell us which of the two we are in.
PROBE_BYTES=$((2 * 1024 * 1024 * 1024))
if [ "$TOTAL_GIB" -lt 24 ]; then
  # three tensors of one GiB are still far past the 8 MiB L2
  PROBE_BYTES=$((1024 * 1024 * 1024))
fi
python bench_peak_bw.py --output "$ART/peak_bandwidth_$TAG.json" --bytes "$PROBE_BYTES" \
  || echo "  (the bandwidth probe did not run; the campaign continues)"
python - "$ART/peak_bandwidth_$TAG.json" <<'PY'
import json, pathlib, sys
ref = {"read_sum": 1611.4, "copy": 1436.4, "triad": 1516.2}
path = pathlib.Path(sys.argv[1])
if not path.is_file():
    print("  no probe result")
    raise SystemExit(0)
data = json.loads(path.read_text())
for name, want in ref.items():
    got = data.get("kernels", {}).get(name, {}).get("gbps")
    if got is None:
        print("  %-9s no reading" % name)
        continue
    drift = (got / want - 1) * 100
    flag = "same die" if abs(drift) < 5 else "DIFFERENT MEMORY SYSTEM"
    print("  %-9s %8.1f GB/s  vs %8.1f on the 64G card  %+6.1f%%  %s"
          % (name, got, want, drift, flag))
PY

echo "=== 1. build the candidates ==="
# The digests of the objects the measurements of the ceiling session were taken
# against.  They are the ones preserved in the local snapshot of the instance,
# so a build that hashes differently is a build that has never been measured,
# and the campaign refuses to measure it.  A changed toolchain is a legitimate
# reason to differ, and then the run says so out loud with
# MXFA_ACCEPT_SHA_DRIFT=1 instead of failing in silence.
expect_sha() {
  local file="$1" want="$2" got
  got=$(sha256sum "$file" | cut -d' ' -f1)
  if [ "$got" = "$want" ]; then
    echo "  MATCH    $file  $got"
  elif [ "${MXFA_ACCEPT_SHA_DRIFT:-0}" = "1" ]; then
    echo "  DRIFT    $file  got=$got want=$want  (accepted by MXFA_ACCEPT_SHA_DRIFT=1)"
  else
    echo "  MISMATCH $file"
    echo "    got  $got"
    echo "    want $want"
    echo "  the campaign will not measure a build it cannot identify."
    echo "  if the toolchain changed, re-run with MXFA_ACCEPT_SHA_DRIFT=1 and write down why."
    exit 1
  fi
}

# the champion of the cooperative merge family, and the controls
build_v7() {
  local suffix="$1"; local warps="$2"; local groups="$3"
  local out="mxmmadecv16${suffix}.so"
  if [ -s "$out" ] && [ "${MXFA_REUSE_BUILDS:-0}" = "1" ]; then
    echo "  reusing $out (the digest below is the proof that it is the same bytes)"
    return 0
  fi
  MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_COMBINE_V3=1 \
    MXFA_COMBINE_V7=1 MXFA_COMBINE_V7_WARPS="$warps" \
    MXFA_COMBINE_V7_MAX_GROUPS="$groups" \
    bash build_mma_v16.sh "$suffix" -DMXFA_WARP_BARRIER=1 \
    > "$ART/build_$suffix.log" 2>&1
  test -s "$out" || { echo "BUILD FAILED: $suffix"; exit 1; }
}

# the control arm of the sweeps: one warp per CTA and the merge of v3, the
# family the cooperative merge replaced.  The sweep compares against it, so it
# has to exist; nothing else in this script builds it.
build_v3() {
  if [ -s mxmmadecv16_nw1.so ] && [ "${MXFA_REUSE_BUILDS:-0}" = "1" ]; then
    echo "  reusing mxmmadecv16_nw1.so"
    return 0
  fi
  MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_COMBINE_V3=1 \
    bash build_mma_v16.sh _nw1 -DMXFA_WARP_BARRIER=1 \
    > "$ART/build__nw1.log" 2>&1
  test -s mxmmadecv16_nw1.so || { echo "BUILD FAILED: _nw1"; exit 1; }
}

build_v7 _v7b8 8 0
build_v7 _v7b8g256 8 256
build_v3

echo "=== 1a. the identity of the objects the measurements depend on ==="
# Two objects carry the measurements of this campaign: the control arm of the
# sweep and the champion.  The object with the group limit is built as well,
# because it is the one that falls back to the merge of v3 in the regime of a
# large batch, but no measurement of this campaign names it - the published
# table names the other two - so its digest is recorded and not gated.  The
# digest of the old instance is not the one this source produces: the object
# of the old instance was built from an earlier revision of the path that the
# group limit compiles in, and the revision that is measured today is the one
# in the repository.
expect_sha mxmmadecv16_nw1.so      5acd0a97f37f63b6d3aead2b5427ec5e54daee2e0b9afc80cf76dcbe0f9a1f63
expect_sha mxmmadecv16_v7b8.so     660426a0c85f1dde23e3b836d770213ae13a53f12f0ff9f83108f7a951c50e0e
sha256sum mxmmadecv16_nw1.so mxmmadecv16_v7b8.so mxmmadecv16_v7b8g256.so \
  | tee "$ART/build_sha256.txt"

echo "=== 1b. the merge above sixty four splits ==="
# The law of the CTA count says that one request needs 2048 CTAs to reach
# the bandwidth of the vendor, and at one request that is 256 splits.  The
# merge of v7 cannot take them: it keeps the maxima and the sums of the
# splits in sixty four shared floats.  The v17 build is the decode of the
# champion with the merge of v8, and the decode of the champion is compiled
# from the source of the champion, unchanged.
if [ -s mxmmadecv17_v7b8.so ] && [ "${MXFA_REUSE_BUILDS:-0}" = "1" ]; then
  echo "  reusing mxmmadecv17_v7b8.so"
else
  MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 \
    MXFA_COMBINE_V8_WARPS=8 MXFA_COMBINE_V8_MAX_SPLITS=256 \
    bash build_mma_v17.sh _v7b8 -DMXFA_WARP_BARRIER=1 \
    > "$ART/build_v17_v7b8.log" 2>&1
fi
test -s mxmmadecv17_v7b8.so || { echo "BUILD FAILED: v17"; exit 1; }
echo "=== 1b1. the identity of the merge above sixty four splits ==="
expect_sha mxmmadecv17_v7b8.so     199876e1697f6182fbf2618fa5719b2bbc3211ad421e14e2e485f563f8c757d5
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
  --so g256=mxmmadecv16_v7b8g256.so \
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
  --request 512:256 --request 1024:512 \
  --request 2048:512 --request 4096:1024 \
  --output "$ART/decode_cost_model_$TAG.json" | tail -80

echo "=== 4. the routing table of the served request ==="
V3_SHA=$(sha256sum mxmmadecv16_nw1.so | cut -d' ' -f1)
V7_SHA=$(sha256sum mxmmadecv16_v7b8.so | cut -d' ' -f1)
G256_SHA=$(sha256sum mxmmadecv16_v7b8g256.so | cut -d' ' -f1)
python "$REPO/scripts/build_graph_profile.py" \
  --sweep "$ART/route_table_$TAG.json" \
  --sweep "$ART/route_table_batched_$TAG.json" \
  --output "$ART/graph_profile_$TAG.json" \
  --mode lifetime --request 512:256 --request 1024:512 \
  --request 2048:512 --request 4096:1024 \
  --so-sha256 "v3=$V3_SHA" --so-sha256 "v7b8=$V7_SHA" \
  --so-sha256 "g256=$G256_SHA"

echo "=== 5. the end to end run, the table deciding ==="
echo "    card ${TOTAL_GIB} GiB, engine budget ${GMU}, one request of ${MAXLEN} tokens"
for REPEAT in 1 2 3; do
  python "$REPO/scripts/validate_graph_worker.py" --mode vendor --graphs \
    --capture-sizes 1,2,4 \
    --gpu-memory-utilization "$GMU" \
    --output "$ART/${TAG}_vendor_$REPEAT.json" --model "$MODEL" \
    --prompt-tokens 8128 --max-tokens 64 --max-model-len "$MAXLEN" \
    > "$ART/${TAG}_vendor_$REPEAT.log" 2>&1
  unset MXFA_GRAPH_SPLITS || true
  python "$REPO/scripts/validate_graph_worker.py" --mode mma_graph --graphs \
    --capture-sizes 1,2,4 \
    --gpu-memory-utilization "$GMU" \
    --mma-mode auto --mma-so mxmmadecv16_v7b8.so \
    --graph-profile "$ART/graph_profile_$TAG.json" \
    --output "$ART/${TAG}_table_$REPEAT.json" --model "$MODEL" \
    --prompt-tokens 8128 --max-tokens 64 --max-model-len "$MAXLEN" \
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
