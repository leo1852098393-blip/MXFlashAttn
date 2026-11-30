#!/bin/bash
# The price of the graph.
#
# The count of a split is a parameter of the launch and not a property of the
# binary: the decode kernel divides the key tiles by the count at runtime and
# the merge takes the count at runtime.  What bakes the count into a single
# value is the CUDA graph.  The runtime has two paths for that reason, and
# the eager path already lets the count follow the length of the call:
#
#   graph : splits = max(1, min(limit, graph_splits))   - the routing table
#   eager : splits = max(1, min(limit, tiles))           - the call's own length
#
# So the price of a count that is decided per call is the price of giving up
# the graph, and that price has never been measured.  This session measures it
# with four arms - the graph and no graph, at 52 counts and at 104 counts -
# and a guard that has to pass before any number is read: an eager arm that
# quietly fell back to the vendor measures the vendor, and a graph arm whose
# count was not baked measures something else entirely.
#
# The first run of this session was wrong, and the way it was wrong is worth
# writing down.  The graph arm was run with the mode that forces the
# tensor-core backend.  In that mode the capture asks the routing table for
# the count, and the table refuses the graph when the extent of the graph is
# past the range the table was proven over - which is every graph of a
# service, because the extent of a graph is the width of the block table and
# the width of the block table is the pool.  The refusal left the capture with
# a count of one, and the decode without the parallelism of the splits is an
# order of magnitude slower than the vendor it was supposed to beat:  10.1
# tok/s against 101.  The graph arm therefore runs in the mode the campaign
# ships in, where the table decides the count, and the eager arm runs in the
# mode that forces the operator, where the count is the limit of the
# operator.  Both arms then run the same count, and the only difference
# between them is the capture.
set -uo pipefail

export MACA_HOME=/opt/maca
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/omni/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export PATH=/opt/conda/bin:/opt/maca/mxgpu_llvm/bin:/usr/local/bin:/usr/bin:/bin

ROOT=${MXFA_REMOTE_ROOT:-/root/mxfa_ceiling_20261126}
export PYTHONPATH=$ROOT/repo
REPO=$ROOT/repo
ART=$ROOT/artifacts/campaign
MODEL=${MXFA_MODEL:-/mnt/moark-models/Qwen3-4B}
TAG=${MXFA_TAG:-session38b}
PROMPT=${MXFA_PROMPT:-8128}
MAXLEN=${MXFA_MAX_LEN:-8192}
ROUNDS=${MXFA_ROUNDS:-2}
COUNTS=${MXFA_COUNTS:-"52 104"}
cd "$REPO/csrc_native" || exit 1

echo "=== 1. the four arms ==="
for count in $COUNTS; do
  for mode in graph eager; do
    for r in $(seq 1 "$ROUNDS"); do
      OUT="$ART/${TAG}_${mode}${count}_${r}.json"
      if [ -f "$OUT" ]; then
        echo "  $mode $count r$r already done"
        continue
      fi
      if [ "$mode" = "graph" ]; then
        # the graph path: the count comes from the routing table and is baked
        # into the capture.  The mode is the one the campaign ships in.
        ARGS=(--mode mma_graph
              --graphs
              --capture-sizes 1,2,4
              --gpu-memory-utilization 0.8
              --output "$OUT"
              --model "$MODEL"
              --prompt-tokens "$PROMPT"
              --max-tokens 64
              --max-model-len "$MAXLEN"
              --mma-so mxmmadecv19_swz.so
              --mma-splits "$count"
              --graph-profile "$ART/graph_profile_session35_c${count}.json")
      else
        # the eager path: the count is the limit of the operator, clamped by the
        # tiles of the sequence the call actually has.  The mode of the
        # worker is the same as the graph arm on purpose - it is the flag
        # that decides whether the engine captures a CUDA graph, and nothing
        # else may differ between the two arms.
        ARGS=(--mode mma_graph
              --capture-sizes 1,2,4
              --gpu-memory-utilization 0.8
              --output "$OUT"
              --model "$MODEL"
              --prompt-tokens "$PROMPT"
              --max-tokens 64
              --max-model-len "$MAXLEN"
              --mma-mode force
              --mma-so mxmmadecv19_swz.so
              --mma-splits "$count")
      fi
      echo "  --- $mode $count r$r ---"
      date
      python "$REPO/scripts/validate_graph_worker.py" "${ARGS[@]}" \
        > "$ART/${TAG}_${mode}${count}_${r}.log" 2>&1
      echo "  $mode $count r$r rc=$?"
      date
    done
  done
done

echo "=== 2. the guard and the reading ==="
python - "$ART" "$TAG" "$ROUNDS" "$COUNTS" <<'PY'
import json
import pathlib
import statistics
import sys

art = pathlib.Path(sys.argv[1])
tag = sys.argv[2]
rounds = int(sys.argv[3])
counts = [int(x) for x in sys.argv[4].split()]

rows = []
bad = 0
for count in counts:
    for mode in ("graph", "eager"):
        speeds = []
        for r in range(1, rounds + 1):
            path = art / ("%s_%s%d_%d.json" % (tag, mode, count, r))
            if not path.is_file():
                print("  %-6s %-4d r%d  NO RESULT" % (mode, count, r))
                bad += 1
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            dispatch = payload.get("dispatch") or {}
            mma = [c for c in (dispatch.get("combinations") or [])
                   if c.get("path") == "mma_split_decode"]
            used = sorted({c.get("kv_splits") for c in mma})
            match = payload.get("cached_pass_matches")
            speed = payload.get("cached_pass_tokens_per_second")
            ok = bool(mma) and used == [count] and match is True and speed
            if not ok:
                bad += 1
                print("  %-6s %-4d r%d  NOT THE ARM: splits=%s matches=%s speed=%s"
                      % (mode, count, r, used, match, speed))
            if speed:
                speeds.append(speed)
        if speeds:
            rows.append((mode, count, statistics.median(speeds), len(speeds),
                         100.0 * (max(speeds) - min(speeds)) / statistics.mean(speeds)))

if not rows:
    raise SystemExit("no arm produced a number")
print()
print("%-6s %-5s %-4s %12s %10s" % ("mode", "count", "n", "median tok/s", "spread"))
for mode, count, median, n, spread in rows:
    print("%-6s %-5d %-4d %12.3f %9.2f%%" % (mode, count, n, median, spread))

print()
for count in counts:
    got = {mode: median for mode, c, median, n, s in rows if c == count}
    if "graph" in got and "eager" in got:
        print("  count %d: the eager path costs %+.2f%% against the graph"
              % (count, 100.0 * (got["eager"] - got["graph"]) / got["graph"]))
if bad:
    print()
    print("GUARD FAILED: %d of the runs did not run the arm they name" % bad)
else:
    print()
    print("the guard passed: every run ran the count it names, and every one of "
          "them matched the vendor token for token")
PY

echo "SESSION38B DONE"
