#!/bin/bash
# The recipe of the champion, and the gate of the bounded family with it.
#
# The champion of the campaign was built by session 29 with one flag that the
# build script does not carry by default:  MXFA_WARP_BARRIER=1, which turns
# the barrier of the CTA into the barrier of the warp.  Every build that the
# script makes without it is seventeen per cent slower, which is what made
# the bounded family look expensive.
#
# This script builds the champion with its own recipe and its own names, and
# the three bounded builds with the same recipe, and measures the four in one
# sweep.
set -uo pipefail
export MACA_HOME=/opt/maca MACA_PATH=/opt/maca MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/omni/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export PATH=/opt/conda/bin:/opt/maca/mxgpu_llvm/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONPATH=/root/mxfa_ceiling_20261126/repo
ROOT=/root/mxfa_ceiling_20261126
ART=$ROOT/artifacts/campaign
REPO=$ROOT/repo
cd "$REPO/csrc_native" || exit 1
mkdir -p "$ART"

echo "=== the champion of the campaign, kept ==="
cp -p mxmmadecv19_swz.so /tmp/champion_campaign.so
sha256sum /tmp/champion_campaign.so

echo "=== the champion rebuilt with its own recipe and its own names ==="
date
MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_SWIZZLE=1 MXFA_NWARP=1 \
  bash build_mma_v19.sh _swz -DMXFA_WARP_BARRIER=1 > /tmp/build_champ.log 2>&1
echo "build rc=$?"
sha256sum mxmmadecv19_swz.so
if cmp -s mxmmadecv19_swz.so /tmp/champion_campaign.so; then
  echo "  THE CHAMPION IS REPRODUCIBLE: the recipe of session 29 rebuilds it byte for byte"
else
  echo "  THE CHAMPION IS NOT REPRODUCIBLE"
fi
cp -p mxmmadecv19_swz.so /tmp/champion_rebuilt.so

echo "=== the three bounded builds, with the recipe of the champion ==="
# the script of v20 takes the suffix, the script of v21 takes the version and
# the suffix
MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_SWIZZLE=1 MXFA_NWARP=1 \
  bash build_mma_v20.sh _swz > /tmp/build_v20.log 2>&1
echo "  v20: rc=$? $(sha256sum mxmmadecv20_swz.so | cut -d' ' -f1)"
MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_SWIZZLE=1 MXFA_NWARP=1 \
  bash build_mma_v21.sh 21 _swz > /tmp/build_v21.log 2>&1
echo "  v21: rc=$? $(sha256sum mxmmadecv21_swz.so | cut -d' ' -f1)"
MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_SWIZZLE=1 MXFA_NWARP=1 \
  bash build_mma_v21.sh 22 _swz > /tmp/build_v22.log 2>&1
echo "  v22: rc=$? $(sha256sum mxmmadecv22_swz.so | cut -d' ' -f1)"
date

echo "=== the gate: the champion and the three bounds, one sweep ==="
python bench_route_table.py \
  --output "$ART/route_table_session44_bounded.json" \
  --so "champ=mxmmadecv19_swz.so" \
  --so "v20=mxmmadecv20_swz.so" \
  --so "v21=mxmmadecv21_swz.so" \
  --so "v22=mxmmadecv22_swz.so" \
  --batches 1 8 16 32 \
  --seqlens 8192 \
  --gq 4 8 \
  --splits 8 16 32 48 52 \
  --head-dims 128 \
  --kv-heads 8 \
  --page-size 16 \
  --rounds 9 --warmup 2 \
  --pages scatter \
  --seed 20261130 \
  --source-commit "bounded-with-the-recipe-of-the-champion" 2>&1 | grep -E 'CASE|WROTE'

echo "=== the reading ==="
python - "$ART/route_table_session44_bounded.json" <<'PY'
import json
import pathlib
import statistics
import sys

payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
rows = []
for case in payload.get("cases") or []:
    timing = case.get("timing_samples_ms") or {}
    quality = case.get("quality") or {}
    by_split = {}
    for name in timing:
        if not name.startswith("mma_s"):
            continue
        split, _, label = name[len("mma_s"):].partition("_")
        by_split.setdefault(int(split), {})[label] = name
    for split, labels in sorted(by_split.items()):
        if "champ" not in labels:
            continue
        def median(label):
            samples = timing.get(labels.get(label, "")) or []
            return statistics.median(samples) if samples else None
        base = median("champ")
        if not base:
            continue
        row = {"batch": case.get("batch"), "gq": case.get("gq"),
               "splits": split, "champ": base}
        for label in ("v20", "v21", "v22"):
            value = median(label)
            row[label] = value
            row["d_" + label] = (100.0 * (value - base) / base) if value else None
            q = quality.get(labels.get(label, "")) or {}
            row["e_" + label] = q.get("max_abs_err_vs_vendor")
            row["f_" + label] = q.get("all_finite")
        rows.append(row)

print("%5s %4s %6s %10s %9s %9s %9s" % ("batch", "gq", "split", "champ", "v20", "v21", "v22"))
for row in rows:
    line = "%5s %4s %6s %10.4f" % (row["batch"], row["gq"], row["splits"], row["champ"])
    for label in ("v20", "v21", "v22"):
        delta = row.get("d_" + label)
        line += " %+8.2f%%" % delta if delta is not None else " %9s" % "-"
    print(line)

print()
for label in ("v20", "v21", "v22"):
    deltas = [abs(r["d_" + label]) for r in rows if r.get("d_" + label) is not None]
    errs = [r.get("e_" + label) for r in rows if r.get("e_" + label) is not None]
    finite = all(r.get("f_" + label) for r in rows if r.get("f_" + label) is not None)
    print("%s: the largest difference from the champion %s, the largest error %s, "
          "every case finite %s"
          % (label, ("%.2f%%" % max(deltas)) if deltas else "-",
             max(errs) if errs else None, finite))
PY
echo "GATE44 DONE"
