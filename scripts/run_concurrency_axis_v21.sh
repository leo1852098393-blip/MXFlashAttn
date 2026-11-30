#!/bin/bash
# The concurrency axis of the end to end decode, with the v21 decode.
#
# The v21 decode is the champion with one rule changed:  the page id of a tile
# is read exactly when the tile has a key inside the sequence, so the page that the
# address names is a page the request owns.  That rule is what makes the service
# a batch above one, because a service hands the decode rows that are as long
# as the pool allows while only the first pages of a row belong to the request
# that owns it.
#
# This session runs the same tiers as session40, with the v21 build in the
# table, and adds the champion as a third arm of the single request tier:  the
# two arms share the machine and the session, so the difference between them
# is the cost of the bound and not the drift of the machine.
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
cd "$ROOT" || exit 1
mkdir -p logs

SINGLE=$ART/graph_profile_session35_c52.json
BATCHED=$ART/graph_profile_session40_batched.json
SINGLE_V21=$ART/graph_profile_session41_single_v21.json
BATCHED_V21=$ART/graph_profile_session41_batched_v21.json
V21_SHA=$(sha256sum "$REPO/csrc_native/mxmmadecv21_swz.so" | cut -d' ' -f1)
echo "the v21 artifact: $V21_SHA"

python "$REPO/scripts/make_build_variant_table.py" "$SINGLE" "$SINGLE_V21" \
  --build "swz:v21:mxmmadecv21_swz.so:$V21_SHA" \
  --note "the count axis table with the v21 decode in place of the champion"
python "$REPO/scripts/make_build_variant_table.py" "$BATCHED" "$BATCHED_V21" \
  --build "swz:v21:mxmmadecv21_swz.so:$V21_SHA" \
  --build "g256:v21:mxmmadecv21_swz.so:$V21_SHA" \
  --note "the batch axis table with the v21 decode in place of every build"

run_tier () {
  local tag=$1 prompt=$2 requests=$3 rounds=$4 maxlen=$5 table=$6
  shift 6
  echo "=== tier $tag: prompt $prompt, $requests requests, $rounds rounds ==="
  date
  local arms=(--arm vendor=vendor)
  for arm in "$@"; do
    arms+=(--arm "$arm")
  done
  python "$REPO/scripts/run_e2e_ab.py" \
    --artifact-dir "$ART" \
    --tag "session41_$tag" \
    --repo "$REPO" \
    --cwd "$REPO/csrc_native" \
    --model "$MODEL" \
    --max-model-len "$maxlen" \
    --prompt-tokens "$prompt" \
    --max-tokens 64 \
    --repeats "$rounds" \
    --sleep 10 \
    --capture-sizes 1,2,4,8,16,32,64 \
    --mma-so mxmmadecv21_swz.so \
    --requests "$requests" \
    --distinct-prompts \
    "${arms[@]}" \
    --output "$ART/e2e_ab_session41_$tag.json"
  echo "--- tier $tag rc=$? ---"
  date
}

echo "=== 1. the tiers ==="
# the control: one request, the table of the count axis, with the champion as
# a third arm so that the cost of the bound is measured in the same session
run_tier b1 8128 1 2 8192 "$SINGLE" \
  "swz=mma_graph:$SINGLE" "v21=mma_graph:$SINGLE_V21"
# the batch axis: the table of the batch axis, the same context
run_tier b8 8128 8 2 8192 "$BATCHED_V21" \
  "v21=mma_graph:$BATCHED_V21"
run_tier b16 8128 16 2 8192 "$BATCHED_V21" \
  "v21=mma_graph:$BATCHED_V21"
# a shorter context, because the KV of thirty two long contexts is a lot of memory
run_tier b32 4096 32 2 8192 "$BATCHED_V21" \
  "v21=mma_graph:$BATCHED_V21"

echo "=== 2. the guard and the reading ==="
python - "$ART" <<'PY'
import json
import pathlib
import statistics
import sys

art = pathlib.Path(sys.argv[1])
tiers = [
    ("b1", 1, art / "graph_profile_session35_c52.json",
     art / "e2e_ab_session41_b1.json"),
    ("b8", 8, art / "graph_profile_session41_batched_v21.json",
     art / "e2e_ab_session41_b8.json"),
    ("b16", 16, art / "graph_profile_session41_batched_v21.json",
     art / "e2e_ab_session41_b16.json"),
    ("b32", 32, art / "graph_profile_session41_batched_v21.json",
     art / "e2e_ab_session41_b32.json"),
]

bad = 0
rows = []
for tag, requests, table_path, path in tiers:
    if not path.is_file():
        print("  %-4s NO RESULT" % tag)
        bad += 1
        continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    table = json.loads(table_path.read_text(encoding="utf-8"))
    expected = None
    for entry in table.get("classes") or []:
        if int(entry.get("batch") or 0) == requests and entry.get("route") == "mma":
            expected = entry
            break
    if expected is None:
        print("  %-4s the table has no class for a batch of %d" % (tag, requests))
        bad += 1
        continue
    splits = expected.get("splits")
    build = expected.get("build")
    arms = payload.get("arms") or {}
    def median(arm):
        return ((arms.get(arm) or {}).get("spread") or {}).get("median")
    vmed = median("vendor")
    smed = median("swz")
    tmed = median("v21")
    for run in payload.get("runs") or []:
        measured = run.get("measured") or {}
        by_path = measured.get("by_path") or {}
        events = by_path.get("mma_split_decode") or 0
        if run.get("arm") == "vendor":
            if events:
                print("  %-4s the vendor arm dispatched %s MMA events"
                      % (tag, events))
                bad += 1
        else:
            if not events:
                print("  %-4s the arm %s never reached the tensor core decode"
                      % (tag, run.get("arm")))
                bad += 1
            if measured.get("matches") is not True:
                print("  %-4s the tokens of the arm %s differ from the vendor"
                      % (tag, run.get("arm")))
                bad += 1
    if vmed and tmed:
        rows.append({
            "tag": tag, "requests": requests, "splits": splits,
            "build": build, "vendor": vmed, "swz": smed, "v21": tmed,
            "gain_pct": 100.0 * (tmed - vmed) / vmed,
            "cost_pct": (100.0 * (tmed - smed) / smed) if smed else None,
        })

print()
print("%-4s %4s %6s %6s %12s %12s %12s %9s %9s"
      % ("tier", "req", "split", "build", "vendor", "swz", "v21", "gain",
         "cost"))
for row in rows:
    print("%-4s %4d %6s %6s %12.3f %12.3f %12.3f %+8.2f%% %8s"
          % (row["tag"], row["requests"], row["splits"], row["build"],
             row["vendor"], row["swz"] or 0.0, row["v21"],
             row["gain_pct"],
             ("%+.2f%%" % row["cost_pct"]) if row["cost_pct"] is not None
             else "-"))

if bad:
    print()
    print("GUARD FAILED: %d problems" % bad)
else:
    print()
    print("the guard passed: the vendor arm never reached the tensor core "
          "decode, every MMA arm did, and the tokens matched")
PY

echo "SESSION41 DONE"
